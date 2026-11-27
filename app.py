import streamlit as st
import pandas as pd
import pulp
from collections import defaultdict, deque

st.set_page_config(page_title="Cloud AI Resource Optimizer", page_icon="☁️", layout="wide")
st.title("☁️ بهینه‌ساز تخصیص منابع ابری و وظایف هوش مصنوعی")
st.caption("0/1 Multidimensional Knapsack · ILP دقیق در برابر Greedy · Dependencies · Conflicts")

DEFAULT_TASKS = [
    {"id":"A","name":"پیش‌پردازش داده‌ها","value":18,"gpu":2,"ram":8,"energy":5,"dependencies":"","conflicts":""},
    {"id":"B","name":"آموزش مدل پایه","value":24,"gpu":3,"ram":12,"energy":8,"dependencies":"A","conflicts":"D"},
    {"id":"C","name":"خط لوله داده","value":14,"gpu":1,"ram":5,"energy":3,"dependencies":"","conflicts":""},
    {"id":"D","name":"آموزش مدل جایگزین","value":27,"gpu":4,"ram":14,"energy":10,"dependencies":"A","conflicts":"B"},
    {"id":"E","name":"ارزیابی مدل","value":12,"gpu":1,"ram":4,"energy":2,"dependencies":"B","conflicts":""},
]

def ids(value):
    if pd.isna(value) or not str(value).strip():
        return []
    return [v.strip() for v in str(value).replace(";", ",").split(",") if v.strip()]

def prepare_and_validate(df):
    errors = []
    df = df.copy()
    df["id"] = df["id"].fillna("").astype(str).str.strip()
    if (df["id"] == "").any():
        errors.append("شناسه وظیفه نمی‌تواند خالی باشد.")
    if df["id"].duplicated().any():
        errors.append("شناسه وظایف باید یکتا باشد.")
    for col in ["value", "gpu", "ram", "energy"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            errors.append(f"ستون {col} باید فقط مقدار عددی داشته باشد.")
        elif (df[col] < 0).any():
            errors.append(f"ستون {col} نمی‌تواند مقدار منفی داشته باشد.")
    known = set(df["id"])
    for _, row in df.iterrows():
        task_id = row["id"]
        for field in ["dependencies", "conflicts"]:
            for other in ids(row.get(field, "")):
                if other not in known:
                    errors.append(f"وظیفه {task_id}: شناسه {other} در {field} وجود ندارد.")
                if other == task_id:
                    errors.append(f"وظیفه {task_id} نمی‌تواند به خودش وابسته یا با خودش ناسازگار باشد.")
    return df, list(dict.fromkeys(errors))

def dependency_cycle(df):
    deps = {r["id"]: ids(r["dependencies"]) for _, r in df.iterrows()}
    visiting, visited = set(), set()
    def visit(node):
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for parent in deps[node]:
            if visit(parent):
                return True
        visiting.remove(node)
        visited.add(node)
        return False
    return any(visit(n) for n in deps if n not in visited)

def solve_ilp(df, caps, pair_energy):
    rec = df.set_index("id").to_dict("index")
    task_ids = list(rec)
    model = pulp.LpProblem("Cloud_AI_Allocation", pulp.LpMaximize)
    x = {t: pulp.LpVariable(f"x_{i}", cat="Binary") for i, t in enumerate(task_ids)}
    model += pulp.lpSum(rec[t]["value"] * x[t] for t in task_ids)

    for resource in ["gpu", "ram", "energy"]:
        base_use = pulp.lpSum(rec[t][resource] * x[t] for t in task_ids)
        if resource == "energy" and pair_energy:
            interaction_use = pulp.lpSum(
                amount * x[a] * x[b] for (a, b), amount in pair_energy.items()
            )
            model += base_use + interaction_use <= caps[resource], "capacity_energy"
        else:
            model += base_use <= caps[resource], f"capacity_{resource}"

    for t in task_ids:
        for parent in ids(rec[t].get("dependencies", "")):
            model += x[t] <= x[parent], f"dependency_{t}_{parent}"

    conflict_pairs = set()
    for t in task_ids:
        for other in ids(rec[t].get("conflicts", "")):
            conflict_pairs.add(tuple(sorted((t, other))))
    for k, (a, b) in enumerate(sorted(conflict_pairs)):
        model += x[a] + x[b] <= 1, f"conflict_{k}"

    status = model.solve(pulp.PULP_CBC_CMD(msg=False))
    label = pulp.LpStatus[status]
    if label != "Optimal":
        return label, [], 0.0
    selected = [t for t in task_ids if pulp.value(x[t]) > 0.5]
    return label, selected, sum(rec[t]["value"] for t in selected)

def greedy(df, caps, pair_energy):
    """Dependency-aware greedy: value divided by normalized additive resource cost."""
    rec = df.set_index("id").to_dict("index")
    order = list(rec)
    selected = set()
    used = {"gpu":0.0, "ram":0.0, "energy":0.0}

    def closure(t, stack=None):
        stack = set() if stack is None else stack
        if t in selected:
            return set()
        if t in stack:
            return {t}
        stack = stack | {t}
        result = {t}
        for parent in ids(rec[t].get("dependencies", "")):
            result |= closure(parent, stack)
        return result

    def ratio(t):
        denom = sum(rec[t][r] / max(float(caps[r]), 1.0) for r in ["gpu","ram","energy"])
        return rec[t]["value"] / max(denom, 1e-9)

    def feasible(bundle):
        candidate = selected | bundle
        for a in bundle:
            for b in ids(rec[a].get("conflicts", "")):
                if b in candidate:
                    return False
        for r in used:
            if used[r] + sum(rec[t][r] for t in bundle) > caps[r] + 1e-9:
                return False
        # Interaction energy is charged for every selected pair in the candidate.
        extra = sum(v for (a,b),v in pair_energy.items() if a in candidate and b in candidate)
        base = sum(rec[t]["energy"] for t in candidate)
        return base + extra <= caps["energy"] + 1e-9

    for t in sorted(order, key=ratio, reverse=True):
        bundle = closure(t) - selected
        if bundle and feasible(bundle):
            selected |= bundle
            for r in used:
                used[r] += sum(rec[j][r] for j in bundle)
    return [t for t in order if t in selected], sum(rec[t]["value"] for t in selected)

def topo_order(df, selected):
    rec = df.set_index("id").to_dict("index")
    selected = set(selected)
    indegree = {t:0 for t in selected}
    children = defaultdict(list)
    for t in selected:
        for parent in ids(rec[t].get("dependencies", "")):
            if parent in selected:
                indegree[t] += 1
                children[parent].append(t)
    q = deque([t for t in selected if indegree[t] == 0])
    result = []
    while q:
        t = q.popleft()
        result.append(t)
        for child in children[t]:
            indegree[child] -= 1
            if indegree[child] == 0:
                q.append(child)
    return result

def resource_summary(df, selected, pair_energy):
    rec = df.set_index("id").to_dict("index")
    chosen = set(selected)
    energy_interaction = sum(v for (a,b),v in pair_energy.items() if a in chosen and b in chosen)
    return {
        "ارزش کل": sum(rec[t]["value"] for t in selected),
        "GPU مصرفی": sum(rec[t]["gpu"] for t in selected),
        "RAM مصرفی (GB)": sum(rec[t]["ram"] for t in selected),
        "انرژی پایه": sum(rec[t]["energy"] for t in selected),
        "انرژی تعاملی": energy_interaction,
        "کل انرژی": sum(rec[t]["energy"] for t in selected) + energy_interaction,
    }

with st.sidebar:
    st.header("ظرفیت منابع")
    gpu_cap = st.slider("ظرفیت GPU (ساعت)", 0, 100, 8)
    ram_cap = st.slider("ظرفیت RAM (GB)", 0, 512, 32)
    energy_cap = st.slider("بودجه انرژی/کربن", 0, 500, 30)
    st.divider()
    st.caption("مقادیر نمونه‌اند؛ ظرفیت‌ها و وظایف را متناسب با سناریوی پروژه تغییر دهید.")

st.subheader("۱) تعریف وظایف")
st.write("شناسه‌های وابستگی و ناسازگاری را با کاما جدا کنید. مثال: `A,B`")
edited = st.data_editor(
    pd.DataFrame(DEFAULT_TASKS), num_rows="dynamic", use_container_width=True, hide_index=True,
    column_config={
        "id": st.column_config.TextColumn("شناسه", required=True),
        "name": st.column_config.TextColumn("نام وظیفه"),
        "value": st.column_config.NumberColumn("ارزش", min_value=0),
        "gpu": st.column_config.NumberColumn("GPU (ساعت)", min_value=0),
        "ram": st.column_config.NumberColumn("RAM (GB)", min_value=0),
        "energy": st.column_config.NumberColumn("انرژی پایه", min_value=0),
        "dependencies": st.column_config.TextColumn("وابستگی‌ها"),
        "conflicts": st.column_config.TextColumn("ناسازگاری‌ها"),
    },
)
tasks, errors = prepare_and_validate(edited)
if errors:
    for e in errors: st.error(e)
    st.stop()
if dependency_cycle(tasks):
    st.error("در وابستگی‌ها چرخه وجود دارد؛ برای ساخت نقشه راه، وابستگی‌ها باید بدون چرخه باشند.")
    st.stop()

st.subheader("۲) انرژی تعاملی (اختیاری)")
st.caption("اگر دو وظیفه با هم اجرا شوند انرژی اضافه مصرف می‌کنند، اینجا مقدار آن را وارد کنید. در صورت نداشتن داده، مقدار را صفر بگذارید.")
pair_energy = {}
pairs = [(a,b) for i,a in enumerate(tasks["id"]) for b in list(tasks["id"])[i+1:]]
if pairs:
    with st.expander("تنظیم انرژی اضافه برای زوج وظایف"):
        for a,b in pairs:
            amount = st.number_input(f"انرژی اضافه {a} + {b}", min_value=0.0, value=0.0, step=1.0, key=f"pair_{a}_{b}")
            if amount:
                pair_energy[(a,b)] = amount

caps = {"gpu":float(gpu_cap), "ram":float(ram_cap), "energy":float(energy_cap)}
st.subheader("۳) اجرای بهینه‌سازی")
if st.button("حل با ILP و مقایسه با Greedy", type="primary", use_container_width=True):
    status, ilp_selected, ilp_value = solve_ilp(tasks, caps, pair_energy)
    greedy_selected, greedy_value = greedy(tasks, caps, pair_energy)
    st.session_state["result"] = {
        "status":status, "ilp":ilp_selected, "ilp_value":ilp_value,
        "greedy":greedy_selected, "greedy_value":greedy_value,
        "tasks":tasks.copy(), "pair_energy":pair_energy, "caps":caps
    }

if "result" in st.session_state:
    res = st.session_state["result"]
    if res["status"] != "Optimal":
        st.warning(f"حل‌کننده وضعیت {res['status']} را برگرداند؛ برای این ورودی جواب بهینه تأیید نشده است.")
    left,right = st.columns(2)
    left.metric("ارزش جواب دقیق ILP", f'{res["ilp_value"]:.2f}')
    right.metric("ارزش جواب حریصانه", f'{res["greedy_value"]:.2f}')
    if res["ilp_value"] > 0:
        st.metric("اختلاف ارزش نسبت به ILP", f'{100*(res["ilp_value"]-res["greedy_value"])/res["ilp_value"]:.1f}%')
    st.subheader("۴) مقایسه مصرف منابع")
    summary = pd.DataFrame([
        resource_summary(res["tasks"], res["ilp"], res["pair_energy"]),
        resource_summary(res["tasks"], res["greedy"], res["pair_energy"])
    ], index=["ILP دقیق", "Greedy"])
    st.dataframe(summary, use_container_width=True)

    rec = res["tasks"].set_index("id").to_dict("index")
    st.subheader("۵) نقشه راه وظایف انتخاب‌شده")
    roadmap = topo_order(res["tasks"], res["ilp"])
    if roadmap:
        st.write(" → ".join(roadmap))
        st.dataframe(pd.DataFrame([{"ترتیب":i+1,"شناسه":t,"وظیفه":rec[t]["name"]} for i,t in enumerate(roadmap)]), use_container_width=True)
    else:
        st.info("هیچ وظیفه‌ای انتخاب نشده است.")

    st.subheader("۶) شناسایی منبع گلوگاه")
    totals = resource_summary(res["tasks"], res["ilp"], res["pair_energy"])
    used_ratio = {
        "GPU": totals["GPU مصرفی"] / res["caps"]["gpu"] if res["caps"]["gpu"] else (1 if totals["GPU مصرفی"] else 0),
        "RAM": totals["RAM مصرفی (GB)"] / res["caps"]["ram"] if res["caps"]["ram"] else (1 if totals["RAM مصرفی (GB)"] else 0),
        "انرژی/کربن": totals["کل انرژی"] / res["caps"]["energy"] if res["caps"]["energy"] else (1 if totals["کل انرژی"] else 0),
    }
    bottleneck = max(used_ratio, key=used_ratio.get)
    st.write(f"منبع با بیشترین نسبت مصرف به ظرفیت در جواب ILP: **{bottleneck}** ({used_ratio[bottleneck]*100:.1f}%).")
    st.bar_chart(pd.DataFrame({"نسبت مصرف به ظرفیت":used_ratio}))

    st.subheader("وظایف انتخاب‌شده در هر روش")
    st.write("**ILP:** " + (", ".join(res["ilp"]) if res["ilp"] else "هیچ‌کدام"))
    st.write("**Greedy:** " + (", ".join(res["greedy"]) if res["greedy"] else "هیچ‌کدام"))
    st.download_button("دانلود مقایسه CSV", summary.to_csv().encode("utf-8-sig"), "comparison.csv", "text/csv")

st.divider()
st.caption("توجه: الگوریتم حریصانه یک ابتکار است و تضمین بهینگی ندارد. ILP در این مدل با حل‌کننده CBC اجرا می‌شود. انرژی تعاملی فقط در صورت وارد کردن مقادیر غیرصفر لحاظ می‌شود.")

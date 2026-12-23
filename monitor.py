import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from evidently.report import Report
from evidently.metrics import DataDriftTable
from prometheus_client import Gauge, CollectorRegistry, write_to_textfile

d = pd.read_csv("titanic.csv")[
    ["age", "pclass", "fare", "sibsp", "parch", "sex", "survived"]
]
d.sex = d.sex.eq("female").astype(int)
train, ref = train_test_split(d, test_size=0.35, random_state=42, stratify=d.survived)
for x in [train, ref]:
    x["age"] = x.age.fillna(train.age.median())
# Отдельно проверяю каждый сдвиг на тех же пассажирах.
cur = ref.copy()
cur.age += 5
cur = cur.drop(cur[cur.survived == 1].sample(frac=0.65, random_state=42).index)
features = list(d.columns[:-1])
model = RandomForestClassifier(random_state=42, min_samples_leaf=4).fit(
    train[features], train.survived
)
r = Report(metrics=[DataDriftTable()])
r.run(reference_data=ref, current_data=cur)
r.save_html("drift.html")

drift = r.as_dict()["metrics"][0]["result"]["drift_by_columns"]
pd.DataFrame(
    [
        dict(
            feature=k,
            test=v["stattest_name"],
            p=v["drift_score"],
            drift=v["drift_detected"],
        )
        for k, v in drift.items()
    ]
).to_csv("drift.csv", index=False)

rows = []
scenarios = {
    "reference": ref,
    "age": ref.assign(age=ref.age + 5),
    "classes": ref.loc[cur.index],
    "both": cur,
}
for scenario, data in scenarios.items():
    data = data.assign(pred=model.predict(data[features]))
    for group, g in [
        ("all", data),
        ("male", data[data.sex == 0]),
        ("female", data[data.sex == 1]),
    ]:
        rows.append(
            dict(
                scenario=scenario,
                group=group,
                n=len(g),
                prevalence=g.survived.mean(),
                f1=f1_score(g.survived, g.pred),
                positive_rate=g.pred.mean(),
                recall=recall_score(g.survived, g.pred),
                fpr=g[g.survived == 0].pred.mean(),
            )
        )
results = pd.DataFrame(rows)
results.to_csv("quality.csv", index=False)
print(results.round(4).to_string(index=False))

registry = CollectorRegistry()
metric = Gauge("titanic_f1", "Current F1", registry=registry)
metric.set(results.query("scenario == 'both' and group == 'all'").f1.item())
write_to_textfile("metrics.prom", registry)

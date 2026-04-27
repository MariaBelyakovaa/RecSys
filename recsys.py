import json
import numpy as np
import matplotlib.pyplot as plt

sessions = []
with open("sessions.jsonl") as f:
    for line in f:
        line = line.strip()
        if line:
            sessions.append(json.loads(line))

print(f"Всего сессий: {len(sessions)}")
print(f"Первая сессия: {sessions[0]}")


def get_unique_items(sessions):
    a = []
    for i in range(len(sessions)):
        for j in set(sessions[i]):
            a.append(j)
    result = set(a)
    return len(result)


print(f"Число уникальных товаров: {get_unique_items(sessions)}")

lengths = [len(i) for i in sessions]
minimum = min(lengths)
maximum = max(lengths)
average = np.mean(lengths)
median = np.median(lengths)
print(f"Минимальная длина сессии: {minimum}")
print(f"Максимальная длина сессии: {maximum}")
print(f"Средняя длина сессии: {average}")
print(f"Медиана длин сессии: {median}")

plt.hist(lengths, bins='auto')
plt.title('Распределение длин сессий')
plt.xlabel('Длины сессий')
plt.ylabel('Количество сессий')
plt.axvline(median, color='red', label=f'Медиана = {median:.1f}')
plt.axvline(average, color='black', label=f'Среднее = {average:.1f}')
plt.legend()
plt.show()

print(f"Медиана длин сессии составляет {median:.1f}, средняя длина сессии составляет {average:.1f}")
print("Распределение скошено вправо, что говорит о наличии небольшого числа очень длинных сессий")


def get_frequency(sessions):
    frequency = {}
    for i in sessions:
        for j in i:
            if j in frequency:
                frequency[j] += 1
            else:
                frequency[j] = 1
    return frequency


a = get_frequency(sessions)
b = max(a.values())
c = min(a.values())
keys_max = [k for k, v in a.items() if v == b]
keys_min = [k for k, v in a.items() if v == c]
values = list(a.values())
av_freq = np.mean(values)
median_freq = np.median(values)

print("Наиболее часто просмотриваемый товар", *keys_max, f" - {b} раз")
print("Наиболее редко просматриваемые товары", *keys_min, f"- {c} раз")
print(f"В среднем каждый товар просматривался {av_freq:.1f} раз")
print(f"Медиана частоты просмотров товаров: {median_freq:.1f}")

sorted_freq = sorted(a.items(), key=lambda x: x[1], reverse=True)

print("Топ-10 самых просматриваемых товаров:", end=' ')
top_10_key = []
top_10_value = []
for i in range(10):
    top_10_key.append(sorted_freq[i][0])
    top_10_value.append(sorted_freq[i][1])
    print(sorted_freq[i][0], end=' ')
print()

part_top_10 = sum(top_10_value)/sum(a.values()) * 100
print(f"На топ-10 приходится {part_top_10:.1f}% просмотров")

plt.bar(range(len(top_10_key)), top_10_value, tick_label=top_10_key)
plt.title('Топ-10 наиболее просматриваемых товаров')
plt.xlabel('Идентификатор товара')
plt.ylabel('Количество просмотров')
plt.show()

unique_items = [len(set(s)) for s in sessions]

plt.hist(unique_items, bins='auto')
plt.title('Число уникальных товаров в сессии')
plt.xlabel('Число товаров')
plt.ylabel('Число сессий')
plt.show()

part_unique = [len(set(s))/len(s) for s in sessions]
plt.hist(part_unique, bins='auto')
plt.title('Доля уникальных товаров в сессии')
plt.xlabel('Доля товаров')
plt.ylabel('Число сессий')
plt.axvline(np.mean(part_unique), color='red', label=f'Среднее = {np.mean(part_unique):.1f}')
plt.legend()
plt.show()
print(f"В среднем {np.mean(part_unique)*100:.1f}% товаров в сессии уникальны")

counts = list(a.values())
rare = sum(1 for i in counts if i <= 10)
rare_view = sum(v for k, v in a.items() if v <= 10)
freq_rare = rare/len(a)*100
print(f"Товаров, встретившихся <= 10 раз: {rare}, они составляют {freq_rare:.1f}% от всех товаров")
print(f"Суммарно на них приходится {rare_view} просмотров, что составляет {rare_view/sum(a.values())*100:.1f}% от всех просмотров")


def train_test_split(
    sessions: list[list[int]],
) -> tuple[list[list[int]], list[int]]:
    train_sessions = [session[:-1] for session in sessions]
    test_targets = [session[-1] for session in sessions]
    return train_sessions, test_targets


train_sessions, test_targets = train_test_split(sessions)

train_freq = get_frequency(train_sessions)
sorted_train_freq = sorted(train_freq.items(), key=lambda x: x[1], reverse=True)
train_top_10_key = [i for i,q in sorted_train_freq[:10]]
train_popular = [i for i, q in sorted_train_freq]


def create_graph(train_sessions):
    vertex = []
    for s in train_sessions:
        for i in range(len(s)):
            vertex.append(s[i])
    vertex = set(vertex)
    transition_counts = {}
    out_counts = {}
    for s in train_sessions:
        for i in range(len(s) - 1):
            current = s[i]
            next = s[i+1]
            if current not in transition_counts:
                transition_counts[current] = {}
            if next in transition_counts[current]:
                transition_counts[current][next] += 1
            else:
                transition_counts[current][next] = 1
            if current in out_counts:
                out_counts[current] += 1
            else:
                out_counts[current] = 1
    return vertex, transition_counts, out_counts


vertex, transition_counts, out_counts = create_graph(train_sessions)
total_edges = sum(len(i) for i in transition_counts.values())
avg_out_degree = np.mean(list(out_counts.values()))
median_out_degree = np.median(list(out_counts.values()))

print(f"Всего вершин: {len(vertex)}")
print(f"Всего рёбер: {total_edges}")
print(f"Средняя степень исхода: {avg_out_degree:.2f}, то есть каждый товар в среднем связан с 54 другими")
print(f"Медиана степеней исхода: {median_out_degree:.2f}")
print(f"Распределение переходов скошено вправо, у большинства товаров 15-20 вариантов продолжения, но есть несколько товаров, через которые проходят десятки переходов")

plt.hist(list(out_counts.values()), bins=20)
plt.title('Распределение степеней исхода вершин')
plt.xlabel('Степень исхода')
plt.ylabel('Количество вершин')
plt.axvline(avg_out_degree, color='red', label=f'Среднее = {avg_out_degree:.1f}')
plt.axvline(median_out_degree, color='black', label=f'Медиана = {median_out_degree:.1f}')
plt.legend()
plt.show()

def p(i, j):
    if i not in out_counts or (out_counts[i] == 0):
        return 0.0
    return transition_counts[i].get(j, 0) / out_counts[i]


def recommendation(train_sessions):
    recs = []
    for s in train_sessions:
        last = s[-1]
        if last not in out_counts or out_counts[last] == 0:
            b = [i for i in train_popular if i != last]
            recs.append(b[:10])
            continue
        possibility = []
        for i in vertex:
            if i == last:
                continue
            prob = p(last, i)
            if prob > 0:
                possibility.append((i, prob))
        possibility.sort(key=lambda x: x[1], reverse=True)
        top_items = [item for item, prob in possibility[:10]]
        for item in train_popular:
            if (len(top_items) >= 10):
                break
            if item != last and item not in top_items:
                top_items.append(item)
        recs.append(top_items)
    return recs


cold_count = 0
for s in train_sessions:
    if s[-1] not in out_counts or (out_counts[s[-1]] == 0):
        cold_count += 1
print(f"Доля холодных стартов в тестах: {cold_count/len(train_sessions):.1f}")
if (cold_count == 0):
    print("Для каждого последнего товара есть переходы в обучении")
recommendations = recommendation(train_sessions)


true_items = test_targets


def hit_at_k(
    recommendations: list[list[int]],
    true_items: list[int],
    k: int = 10,
) -> float:
    assert len(recommendations) == len(true_items), \
        "recommendations и true_items должны совпадать по длине"

    hits = 0
    for recs, true_item in zip(recommendations, true_items):
        if true_item in recs[:k]:
            hits += 1

    return hits / len(true_items)


hit_score = hit_at_k(recommendations, test_targets, k=10)
print(f"Hit@10 модели: {hit_score:.4f}")

baseline_recs = [train_top_10_key for _ in range(len(test_targets))]
baseline_hit = hit_at_k(baseline_recs, test_targets, k=10)
print(f"Hit@10 бейзлайна: {baseline_hit:.4f}")

if hit_score > baseline_hit:
    print(f"Модель обходит бейзлайн на {hit_score - baseline_hit:.4f}")
else:
    print("Модель не обходит бейзлайн")
count_true = 0
for t in test_targets:
    if t in train_top_10_key:
        count_true += 1
print(f"Из {len(test_targets)} тестовых целей {count_true} содержатся в топ-10 популярных")

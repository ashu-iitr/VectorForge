from store import VectorStore

store = VectorStore(dim=2)
store.add("a", [1, 0])
store.add("b", [0, 1])
store.add("c", [1, 1])

print(store.search([1, 0], k=2, metric="cosine"))
print(store.search([1, 0], k=2, metric="euclidean"))
print(store.search([1, 0], k=10, metric="dot"))
print(store.search([1, 0]))                     
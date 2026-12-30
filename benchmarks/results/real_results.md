Real data: 20 Newsgroups, N=17786, dim=384, n_clusters=133, IVF build 0.57s

| method | clusters_to_search | query (ms) | recall@10 | speedup |
|---|---|---|---|---|
| brute | - | 5.879 | 1.000 | 1.0x |
| ivf | 1 | 0.137 | 0.507 | 42.8x |
| ivf | 2 | 0.196 | 0.672 | 29.9x |
| ivf | 4 | 0.354 | 0.823 | 16.6x |
| ivf | 8 | 0.663 | 0.903 | 8.9x |
| ivf | 16 | 1.256 | 0.940 | 4.7x |
| ivf | 32 | 2.557 | 0.975 | 2.3x |
| ivf | 64 | 5.246 | 0.996 | 1.1x |

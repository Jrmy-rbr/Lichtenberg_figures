import pstats

# p = pstats.Stats("profile_tree_v2")
p = pstats.Stats("profile_tree_v3")

p.sort_stats("cumtime").print_stats(20)

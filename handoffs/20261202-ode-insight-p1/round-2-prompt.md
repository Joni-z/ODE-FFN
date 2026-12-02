# Round 2

Answer to question 1: **yes, with one addition.** For the W2 twin, measure Part B at epoch 100 and at epoch 120, its last checkpoint, and mark epoch 160 as `N/A — run ended at epoch 120`. Also measure W2 itself at epoch 120, so that the pair can be compared at that epoch. Label every such row clearly.

Standing rule for the rest of this task, so that you need not stop again for the same kind of issue: if a checkpoint that the protocol lists does not exist because a run was stopped by its registered screen, measure the nearest earlier milestone, label the row with the epoch actually used and the reason, and continue. Stop only for a missing or mismatched checkpoint that the records say should exist.

Everything else in the brief stands. Proceed with Parts A, B and C.

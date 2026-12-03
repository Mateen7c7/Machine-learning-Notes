# Scikit-learn splitters: learning order

A suggested order for learning all 15 classes and 2 functions in the [Splitters section of `sklearn.model_selection`](https://scikit-learn.org/stable/api/sklearn.model_selection.html#splitters). The ranking is for learning, not a rule about which splitter to use.

## Beginner

| Rank | Name               | Kind     | What it does                                                              |
| ---- | ------------------ | -------- | ------------------------------------------------------------------------- |
| 1    | `train_test_split` | Function | Makes one training set and one test set.                                  |
| 2    | `KFold`            | Class    | Divides the rows into parts and tests on each part in turn.               |
| 3    | `StratifiedKFold`  | Class    | Does what KFold does while keeping a similar mix of classes in each part. |
| 4    | `ShuffleSplit`     | Class    | Makes several random train/test splits. Test sets can overlap.            |
| 5    | `LeaveOneOut`      | Class    | Tests one row at a time and trains on all the others.                     |

## Intermediate

| Rank | Name                      | Kind  | What it does                                                                            |
| ---- | ------------------------- | ----- | --------------------------------------------------------------------------------------- |
| 6    | `StratifiedShuffleSplit`  | Class | Makes random splits with a similar mix of classes. Test sets can overlap.               |
| 7    | `RepeatedKFold`           | Class | Runs KFold several times, shuffling the rows to remake the folds each time.             |
| 8    | `RepeatedStratifiedKFold` | Class | Repeats StratifiedKFold with new random folds while keeping a similar class mix.        |
| 9    | `GroupKFold`              | Class | Keeps each group, such as all rows from one person, together and tests each group once. |
| 10   | `GroupShuffleSplit`       | Class | Randomly picks whole groups for each test set. A group can be tested more than once.    |
| 11   | `LeaveOneGroupOut`        | Class | Tests one whole group at a time and trains on all the others.                           |

## Advanced

| Rank | Name                   | Kind     | What it does                                                                                 |
| ---- | ---------------------- | -------- | -------------------------------------------------------------------------------------------- |
| 12   | `TimeSeriesSplit`      | Class    | Trains on earlier rows and tests on later rows. Sort the rows by time first.                 |
| 13   | `StratifiedGroupKFold` | Class    | Keeps groups together while trying to keep the class mix similar across folds.               |
| 14   | `LeavePOut`            | Class    | Tests every possible set of P rows and trains on the rest.                                   |
| 15   | `LeavePGroupsOut`      | Class    | Tests every possible set of P whole groups and trains on the rest.                           |
| 16   | `PredefinedSplit`      | Class    | Uses the fold labels you supply instead of choosing the splits for you.                      |
| 17   | `check_cv`             | Function | Turns a setting such as a number of folds into a splitter, or uses the splitter you pass in. |

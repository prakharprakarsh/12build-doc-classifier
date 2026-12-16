# Sweep (leave-templates-out CV on dev, 4 folds)

| config | macro-F1 | accuracy | log loss | ECE |
|---|---|---|---|---|
| svm C=0.1 lexicon=True | 0.801 ± 0.134 | 0.874 | 4.59 | 0.078 |
| lr C=1.0 lexicon=True weight=2.0 | 0.796 ± 0.147 | 0.866 | 5.57 | 0.043 |
| lr C=1.0 lexicon=True weight=4.0 | 0.792 ± 0.154 | 0.863 | 6.99 | 0.033 |
| nb alpha=0.3 lexicon=True | 0.789 ± 0.158 | 0.855 | 11.28 | 0.068 |
| lr C=3.0 lexicon=True | 0.787 ± 0.141 | 0.853 | 5.32 | 0.049 |
| lr C=1.0 lexicon=True | 0.785 ± 0.132 | 0.851 | 4.51 | 0.081 |
| nb alpha=1.0 lexicon=True | 0.782 ± 0.145 | 0.851 | 9.04 | 0.057 |
| nb alpha=0.3 lexicon=False | 0.779 ± 0.166 | 0.843 | 10.25 | 0.063 |
| nb alpha=1.0 lexicon=False | 0.774 ± 0.149 | 0.842 | 7.96 | 0.057 |
| lr C=0.3 lexicon=True | 0.772 ± 0.129 | 0.839 | 3.83 | 0.120 |
| svm C=0.1 lexicon=False | 0.745 ± 0.165 | 0.807 | 4.07 | 0.080 |
| lr C=1.0 lexicon=False | 0.704 ± 0.158 | 0.761 | 3.64 | 0.100 |
| lr C=3.0 lexicon=False | 0.701 ± 0.156 | 0.759 | 4.16 | 0.074 |
| lr C=0.3 lexicon=False | 0.675 ± 0.166 | 0.734 | 3.25 | 0.116 |

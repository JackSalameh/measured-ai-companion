"""Export the chapter 5 scores and Python's results for the MATLAB check wb2_5_check.m."""
import pathlib

import numpy as np
from scipy.io import savemat

import eval5 as ev
import scores5

sc = scores5.scores()
y = (sc["y"] == 0).astype(float)
pnet = ev.softmax(sc["Z"])[:, 0]
env = sc["env"][:, 0]
p = ev.softmax(sc["Z"])
conf, correct = p.max(1), (p.argmax(1) == sc["y"]).astype(float)
d = dict(y=y, pnet=pnet, env=env, Z=sc["Z"], ycls=sc["y"].astype(float), conf=conf, correct=correct,
         auc_net=ev.auc_rank(y, pnet), auc_env=ev.auc_rank(y, env), ece_py=ev.ece(conf, correct),
         cp9=np.array(ev.clopper_pearson(9, 11)), cp6=np.array(ev.clopper_pearson(6, 11)))
for f in (pathlib.Path(__file__).parent / "out" / "g5_ch5.mat", pathlib.Path("/mnt/user-data/outputs/matlab/g5_ch5.mat")):
    f.parent.mkdir(parents=True, exist_ok=True)
    savemat(f, d)
print("written g5_ch5.mat")

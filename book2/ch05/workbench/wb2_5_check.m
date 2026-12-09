% wb2_5_check.m  G5 check for chapter 5 (Volume II): ROC areas with perfcurve, exact intervals with
% binofit, and the expected calibration error, against Python's values stored in g5_ch5.mat.
S = load('g5_ch5.mat');
fid = fopen('matlab_ch5.txt', 'w');
v = ver('MATLAB');
fprintf(fid, '%% MATLAB %s %s, %s, wb2_5_check.m\n', version, v.Release, datestr(now, 'yyyy-mm-dd'));
[~, ~, ~, a1] = perfcurve(S.y(:), S.pnet(:), 1);
[~, ~, ~, a2] = perfcurve(S.y(:), S.env(:), 1);
fprintf(fid, 'auc network matlab %.10f python %.10f difference %.2e\n', a1, S.auc_net, abs(a1 - S.auc_net));
fprintf(fid, 'auc envelope matlab %.10f python %.10f difference %.2e\n', a2, S.auc_env, abs(a2 - S.auc_env));
[~, ci9] = binofit(9, 11, 0.05);
[~, ci6] = binofit(6, 11, 0.05);
fprintf(fid, 'clopper-pearson 9/11 matlab %.6f %.6f python %.6f %.6f difference %.2e\n', ci9, S.cp9, max(abs(ci9(:) - S.cp9(:))));
fprintf(fid, 'clopper-pearson 6/11 matlab %.6f %.6f python %.6f %.6f difference %.2e\n', ci6, S.cp6, max(abs(ci6(:) - S.cp6(:))));
conf = S.conf(:); correct = S.correct(:); n = numel(conf);
bin = min(max(ceil(conf * 10), 1), 10);
e = 0;
for m = 1:10
    s = bin == m;
    if any(s), e = e + sum(s) / n * abs(mean(correct(s)) - mean(conf(s))); end
end
fprintf(fid, 'ece matlab %.10f python %.10f difference %.2e\n', e, S.ece_py, abs(e - S.ece_py));
fclose(fid);
type matlab_ch5.txt

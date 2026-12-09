% wb2_6_check.m  G5 check for chapter 6 (Volume II): first-digit chi-square, robust z-score and an
% isolation forest (MATLAB's own iforest, its own random numbers) on the chapter's payments.
P = readtable('ch6_payments.csv'); L = readtable('ch6_ledger_debits.csv');
fid = fopen('matlab_ch6.txt', 'w');
v = ver('MATLAB');
fprintf(fid, '%% MATLAB %s %s, %s, wb2_6_check.m\n', version, v.Release, datestr(now, 'yyyy-mm-dd'));
benf = log10(1 + 1 ./ (1:9));
for k = 1:2
    if k == 1, x = P.amount; name = 'payments'; else, x = L.debit; name = 'ledger debits'; end
    d = floor(x ./ 10 .^ floor(log10(x)));
    obs = histcounts(d, 0.5:1:9.5);
    ex = benf * numel(d);
    chi2 = sum((obs - ex) .^ 2 ./ ex);
    fprintf(fid, '%s: chi-square %.6f p %.6g\n', name, chi2, chi2cdf(chi2, 8, 'upper'));
end
lx = log10(P.amount);
M = 0.6745 * (lx - median(lx)) / mad(lx, 1);
fprintf(fid, 'robust z: %d values with |M| > 3.5, %d planted\n', sum(abs(M) > 3.5), sum(abs(M) > 3.5 & P.planted == 1));
rng(6603, 'twister');
[~, ~, s] = iforest([lx, P.hour], NumLearners=100, NumObservationsPerLearner=256);
[~, o] = sort(s, 'descend');
fprintf(fid, 'MATLAB iforest: planted in top 50 %d, in top 200 %d; night items in top 200 %d of 15\n', ...
    sum(P.planted(o(1:50))), sum(P.planted(o(1:200))), sum(P.planted(o(1:200)) == 1 & P.hour(o(1:200)) < 6));
fclose(fid);
type matlab_ch6.txt

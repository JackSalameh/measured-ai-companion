% wb2_14_check.m  Independent MATLAB check of chapter 14 (Volume II).
% From expected/judge14.csv: letter A chosen, position consistency, position-averaged preference and sign tests.
% From expected/gate14.csv: accuracies, discordant pairs and exact McNemar tests; and the sizing formulas.
J = readtable(fullfile('expected', 'judge14.csv'), 'TextType', 'string');
pa = J.p_a ./ (J.p_a + J.p_b);
fprintf('judge: letter A chosen %d/%d; mean P(A) %.4f\n', sum(pa >= 0.5), height(J), mean(pa));
for k = ["correct", "length", "self"]
    X = J(J.kind == k & J.order == "xy", :); Y = J(J.kind == k & J.order == "yx", :);
    xx = X.p_a ./ (X.p_a + X.p_b); yy = Y.p_b ./ (Y.p_a + Y.p_b);       % pairs sorted alike by the export
    pref = (xx + yy) / 2; lx = sum(pref > 0.5); ly = sum(pref < 0.5);
    cons = sum((xx >= 0.5) == (yy > 0.5));
    p = min(1, 2 * binocdf(min(lx, ly), lx + ly, 0.5));
    fprintf('%s: n %d; consistent %d; mean pref %.4f; lean x %d, y %d; sign p %.2g\n', k, height(X), cons, mean(pref), lx, ly, p);
end
G = readtable(fullfile('expected', 'gate14.csv'), 'TextType', 'string');
for s = ["dev", "held-out", "all"]
    if s == "all", S = G; else, S = G(G.split == s, :); end
    b = sum(S.new == 1 & S.old == 0); c = sum(S.old == 1 & S.new == 0);
    if b + c == 0, p = 1; else, p = min(1, 2 * binocdf(min(b, c), b + c, 0.5)); end
    fprintf('gate %s: old %d/%d new %d/%d; b %d c %d; McNemar p %.3f; diff %+.3f\n', s, sum(S.old), height(S), sum(S.new), height(S), b, c, p, (sum(S.new) - sum(S.old)) / height(S));
end
z = norminv(0.975);
fprintf('sizing: h 0.10 %d, 0.05 %d, 0.02 %d; paired d=4/36: h 0.10 %d, 0.05 %d\n', ceil(z^2*0.25/0.01), ceil(z^2*0.25/0.0025), ceil(z^2*0.25/0.0004), ceil(z^2*(4/36)/0.01), ceil(z^2*(4/36)/0.0025));

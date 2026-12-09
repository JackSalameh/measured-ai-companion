% wb2_11_check.m  Independent MATLAB check of chapter 11 (Volume II).
% Recomputes, from the exported normalised values (expected/extracted11.csv) and the confidence parts
% (expected/confidence11.csv), the field-level precision and recall with exact (Clopper-Pearson) intervals,
% the invoices with every field right, the threshold sweep and the cheapest threshold for each cost ratio.
% Run from the workbench folder:  wb2_11_check     (needs the Statistics and Machine Learning Toolbox for betainv)

opts = detectImportOptions(fullfile('expected', 'extracted11.csv'), 'TextType', 'string');
opts = setvartype(opts, {'file', 'route', 'field', 'got', 'want'}, 'string');
T = readtable(fullfile('expected', 'extracted11.csv'), opts);
T.got(ismissing(T.got)) = "";
T.want(ismissing(T.want)) = "";
fprintf('wb2_11_check  %d field rows\n', height(T));
routes = ["rules_plain", "rules_layout", "model_plain", "model_layout"];
for k = 1:numel(routes)
    S = T(T.route == routes(k), :);
    ok = S.got == S.want;
    tp = sum(ok & S.want ~= "");
    fp = sum(~ok & S.got ~= "");
    fn = sum(~ok & S.want ~= "");
    [plo, phi] = cp(tp, tp + fp);
    [rlo, rhi] = cp(tp, tp + fn);
    files = unique(S.file);
    allright = 0;
    for j = 1:numel(files)
        allright = allright + all(ok(S.file == files(j)));
    end
    fprintf('%-13s precision %d/%d = %.3f [%.3f, %.3f]; recall %d/%d = %.3f [%.3f, %.3f]; all right %d/%d\n', ...
        routes(k), tp, tp + fp, tp / (tp + fp), plo, phi, tp, tp + fn, tp / (tp + fn), rlo, rhi, allright, numel(files));
end

C = readtable(fullfile('expected', 'confidence11.csv'));
conf = C.rules_pass + C.agree / 8;
n = height(C);
levels = unique([(0:7) / 8, 1 + (0:7) / 8, 2]);
auto = zeros(size(levels)); err = auto;
for j = 1:numel(levels)
    a = conf >= levels(j) - 1e-9;
    auto(j) = sum(a);
    err(j) = sum(a & C.wrong == 1);
end
rev = n - auto;
fprintf('threshold sweep (threshold, automated, wrong among them, reviews):\n');
fprintf('   %.3f  %3d  %3d  %3d\n', [levels; auto; err; rev]);
for ratio = [1 5 20 100]
    cost = rev + ratio * err;
    best = find(cost == min(cost));
    [~, j] = min(err(best));   % ties: fewer errors, then the lower threshold, as in wb2_11_b_review.py
    best = best(j);
    fprintf('ratio %3d: threshold %.3f, automated %d, errors %d, reviews %d, cost %d\n', ...
        ratio, levels(best), auto(best), err(best), rev(best), cost(best));
end

function [lo, hi] = cp(x, n)
    if x == 0, lo = 0; else, lo = betainv(0.025, x, n - x + 1); end
    if x == n, hi = 1; else, hi = betainv(0.975, x + 1, n - x); end
end

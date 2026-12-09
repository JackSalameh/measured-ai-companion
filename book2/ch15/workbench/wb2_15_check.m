% wb2_15_check.m  Independent MATLAB check of chapter 15 (Volume II).
% From expected/spans15.csv: mean and nearest-rank percentiles of the recorded model latency, tokens and cost
% at the chapter's hypothetical prices; and MATLAB's own prctile, which interpolates and so can differ.
S = readtable(fullfile('expected', 'spans15.csv'), 'TextType', 'string');
x = sort(S.latency_ms); n = numel(x);
nr = @(p) x(max(1, ceil(p / 100 * n)));
fprintf('latency (ms): n %d; mean %.0f; nearest-rank p50 %.0f, p90 %.0f, p95 %.0f, p99 %.0f; max %.0f; min %.0f; above mean %d\n', ...
    n, mean(x), nr(50), nr(90), nr(95), nr(99), max(x), min(x), sum(x > mean(x)));
fprintf('MATLAB prctile (interpolated): p50 %.1f, p90 %.1f, p95 %.1f, p99 %.1f\n', prctile(x, [50 90 95 99]));
c = (S.input_tokens * 0.50 + S.output_tokens * 1.50) / 1e6;
fprintf('tokens: input mean %.0f (max %d), output mean %.1f (max %d); cost per thousand requests %.4f mean, %.4f max\n', ...
    mean(S.input_tokens), max(S.input_tokens), mean(S.output_tokens), max(S.output_tokens), 1000 * mean(c), 1000 * max(c));

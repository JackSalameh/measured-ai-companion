% wb2_12_check.m  Independent MATLAB check of chapter 12 (Volume II).
% Recomputes from expected/attempts12.csv (one row per recorded attempt, both harnesses) the tasks accepted on the
% first attempt and after the retry, the exact McNemar tests (agent against workflow, harness 2 against harness 1),
% the model calls and prompt tokens per task, the stop reasons and the self-check counts.
% Run from the workbench folder:  wb2_12_check
T = readtable(fullfile('expected', 'attempts12.csv'), 'TextType', 'string');
fprintf('wb2_12_check  %d attempts\n', height(T));
acc = struct();
for h = 1:2
    F = T(T.harness == h & T.attempt == 1, :);
    S = T(T.harness == h & T.attempt == 2, :);
    n = height(F);
    a = F.verified == 1; w = F.workflow_verified == 1;
    acc.(sprintf('h%d', h)) = a;
    fprintf('harness %d: accepted %d/%d (workflow %d/%d); only agent %d, only workflow %d, McNemar p = %.2g\n', ...
        h, sum(a), n, sum(w), n, sum(a & ~w), sum(w & ~a), mcn(sum(a & ~w), sum(w & ~a)));
    fprintf('   calls per task mean %.2f (max %d); prompt tokens mean %.0f, total %d\n', ...
        mean(F.calls), max(F.calls), mean(F.tokens), sum(F.tokens));
    [u, ~, k] = unique(F.stop);
    fprintf('   stops:'); for j = 1:numel(u), fprintf(' %s %d;', u(j), sum(k == j)); end; fprintf('\n');
    fprintf('   self-check yes on %d of %d rejected runs\n', sum(F.p_yes >= 0.5 & ~a), sum(~a));
    fprintf('   retried %d, accepted on retry %d\n', height(S), sum(S.verified));
end
b = sum(acc.h2 & ~acc.h1); c = sum(acc.h1 & ~acc.h2);
fprintf('harness 2 against 1: only 2 %d, only 1 %d, McNemar p = %.2g\n', b, c, mcn(b, c));

function p = mcn(b, c)
    n = b + c;
    if n == 0, p = 1; else, p = min(1, 2 * binocdf(min(b, c), n, 0.5)); end
end

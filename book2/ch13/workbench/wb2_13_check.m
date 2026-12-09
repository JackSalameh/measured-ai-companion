% wb2_13_check.m  Independent MATLAB check of chapter 13 (Volume II), WB2.13-a.
% From expected/results13.csv (one row per candidate and test) recomputes, per prompt: candidates passing all tests,
% tests passed per candidate and their mean, and the allow cases passed; and the score of a constant refusal.
T = readtable(fullfile('expected', 'results13.csv'), 'TextType', 'string');
fprintf('wb2_13_check  %d rows\n', height(T));
for p = ["vague", "spec"]
    S = T(T.prompt == p, :);
    seeds = unique(S.seed);
    per = arrayfun(@(s) sum(S.passed(S.seed == s)), seeds);
    allow = sum(S.passed(S.expected ~= "refuse"));
    fprintf('%s: all %d; per candidate %s; mean %.1f; allow passed %d of %d\n', p, sum(per == 16), ...
        strjoin(string(per'), ' '), mean(per), allow, sum(S.expected ~= "refuse"));
end
E1 = T(T.prompt == "vague" & T.seed == 1301, :);
fprintf('constant refuse passes %d of %d\n', sum(E1.expected == "refuse"), height(E1));

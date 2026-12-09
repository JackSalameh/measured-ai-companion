% wb2_10_check.m  Independent MATLAB check of chapter 10 (Volume II).
% Needs docs10.json and questions10.json in the same folder. Recomputes the worked examples, the metrics and the
% BM25 and LSA retrieval results of WB2.10-a from the documents, without the Python code.

fprintf('wb2_10_check  MATLAB %s\n', version);
here = fileparts(mfilename('fullpath'));
stop = split("a an and are as at be by can do does for from how i if in is it its me my of on or our so that the their them then there this to was we what when where which who will with you your");

%% 1. worked examples
q = [1 1 0]; a = [2 1 0]; b = [0 1 3];
cs = @(x, y) dot(x, y) / (norm(x) * norm(y));
fprintf('cosine: %.4f %.4f; problem 2: %.4f %.4f\n', cs(q, a), cs(q, b), cs([1 0 1], [1 1 1]), cs([1 0 1], [0 0 2]));
D = {"refund within 30 days of delivery", "refund sent to the card within 10 days", "delivery is free above 39 euros and takes 3 days"};
[s, idf] = bm25(D, "refund days", stop);
fprintf('BM25 example: idf refund %.4f, days %.4f; scores %.4f %.4f %.4f\n', idf(1), idf(2), s);
fprintf('RRF example: doc1 %.5f doc2 %.5f doc3 %.5f\n', 1/62 + 1/61, 1/63 + 1/62, 1/61 + 1/63);
fprintf('MRR example: %.4f\n', (1 + 1/3 + 0 + 1/2) / 4);
mc = @(x, y) min(1, 2 * binocdf(min(x, y), x + y, 0.5));
fprintf('McNemar reranking 10 vs 1: p = %.4f\n', mc(10, 1));
fprintf('problem 3: A %.5f B %.5f\n', 1/62 + 1/69, 2/64);

%% 2. retrieval on the help centre: chunks of 60 words, overlap 20
docs = jsondecode(fileread(fullfile(here, 'docs10.json')));
qs = jsondecode(fileread(fullfile(here, 'questions10.json')));
txt = {}; did = {};
for i = 1:numel(docs)
    w = split(strjoin(string(docs(i).sections), ' '));
    starts = 0:40:max(0, numel(w) - 20 - 1);
    if isempty(starts), starts = 0; end
    for s0 = starts
        txt{end+1} = strjoin(w(s0+1:min(numel(w), s0+60)), ' '); %#ok<SAGROW>
        did{end+1} = docs(i).doc; %#ok<SAGROW>
    end
end
fprintf('chunks: %d\n', numel(txt));
rel = false(numel(qs), numel(txt));
for k = 1:numel(qs)
    for j = 1:numel(txt)
        rel(k, j) = strcmp(did{j}, qs(k).doc) && contains(txt{j}, qs(k).fact);
    end
end
R = zeros(numel(qs), numel(txt));
for k = 1:numel(qs), R(k, :) = bm25(txt, qs(k).question, stop); end
report('BM25', R, rel);
% LSA, rank 40
[V, T] = vocab(txt, stop);
A = zeros(numel(V), numel(txt));
for j = 1:numel(txt), for t = T{j}, A(strcmp(V, t), j) = A(strcmp(V, t), j) + 1; end, end
idfl = log(numel(txt) ./ sum(A > 0, 2));
[U, S, W] = svd(A .* idfl, 'econ'); r = 40;
Dv = W(:, 1:r) * S(1:r, 1:r);
L = zeros(numel(qs), numel(txt));
for k = 1:numel(qs)
    qv = zeros(numel(V), 1);
    for t = terms(qs(k).question, stop), m = strcmp(V, t); qv(m) = qv(m) + 1; end
    e = (qv .* idfl)' * U(:, 1:r);
    for j = 1:numel(txt), L(k, j) = dot(Dv(j, :), e) / (norm(Dv(j, :)) * norm(e) + (norm(e) == 0)); end
end
report('LSA rank 40', L, rel);

function report(name, R, rel)
    nq = size(R, 1); first = nan(nq, 1);
    for k = 1:nq
        [~, o] = sort(-R(k, :));          % stable: ties keep chunk order, as in the Python code
        p = find(rel(k, o), 1);
        if ~isempty(p), first(k) = p; end
    end
    rr = zeros(nq, 1); ok = first <= 10; rr(ok) = 1 ./ first(ok);
    fprintf('%s: R@1 %d R@3 %d R@5 %d R@10 %d of %d; MRR %.3f\n', name, sum(first <= 1), sum(first <= 3), ...
        sum(first <= 5), sum(first <= 10), nq, mean(rr));
end

function t = terms(s, stop)
    w = regexp(lower(char(s)), '[a-z0-9]+(?:[.:-][a-z0-9]+)*', 'match');
    t = string(w(~ismember(w, stop)));
end

function [V, T] = vocab(txt, stop)
    T = cellfun(@(x) terms(x, stop), txt, 'UniformOutput', false);
    V = unique([T{:}]);
end

function [s, idfq] = bm25(txt, query, stop)
    T = cellfun(@(x) terms(x, stop), txt, 'UniformOutput', false);
    N = numel(T); avdl = mean(cellfun(@numel, T));
    qt = unique(terms(query, stop), 'stable');
    s = zeros(1, N); idfq = zeros(1, numel(qt));
    for i = 1:numel(qt)
        n = sum(cellfun(@(d) any(d == qt(i)), T));
        if n == 0, continue, end
        idfq(i) = log(1 + (N - n + 0.5) / (n + 0.5));
        for j = 1:N
            tf = sum(T{j} == qt(i));
            B = 0.25 + 0.75 * numel(T{j}) / avdl;
            s(j) = s(j) + tf / (1.2 * B + tf) * idfq(i);
        end
    end
end

% wb2_17_check.m  Independent MATLAB check of chapter 17 (Volume II): the cost model of WB2.17-a recomputed from
% its stated assumptions, the saving's sensitivity ranking, and the break-even error rate.
a = struct('volume',20000,'person_min',4,'person_eur_min',0.60,'auto_share',0.70,'error_rate',0.10,'error_eur',6, ...
    'tok_in',2500,'tok_out',150,'eur_in',1,'eur_out',4,'calls',1.3,'infra_eur',400,'build_eur',2000, ...
    'buy_eur_q',0.45,'buy_fee',1000,'buy_auto_share',0.65);
hum = @(a) a.volume*a.person_min*a.person_eur_min;
bld = @(a) a.volume*a.calls*(a.tok_in*a.eur_in + a.tok_out*a.eur_out)/1e6 + a.volume*(1-a.auto_share)*a.person_min*a.person_eur_min ...
    + a.volume*a.auto_share*a.error_rate*a.error_eur + a.infra_eur + a.build_eur;
buy = @(a) a.buy_fee + a.volume*a.buy_auto_share*a.buy_eur_q + a.volume*(1-a.buy_auto_share)*a.person_min*a.person_eur_min ...
    + a.volume*a.buy_auto_share*a.error_rate*a.error_eur;
fprintf('people %.0f; built %.0f; bought %.0f; saving %.0f\n', hum(a), bld(a), buy(a), hum(a) - bld(a));
k = {'person_min','person_eur_min','volume','auto_share','error_rate','error_eur','build_eur','infra_eur','calls','tok_in','eur_in','tok_out','eur_out'};
sw = zeros(1, numel(k));
for i = 1:numel(k)
    lo = a; hi = a; lo.(k{i}) = a.(k{i})*0.5; hi.(k{i}) = a.(k{i})*1.5;
    if strcmp(k{i}, 'auto_share'), hi.auto_share = min(1, a.auto_share*1.5); end
    sw(i) = abs((hum(hi) - bld(hi)) - (hum(lo) - bld(lo)));
end
[s, o] = sort(sw, 'descend');
for i = 1:numel(k), fprintf('%s %.0f\n', k{o(i)}, s(i)); end
z = a; z.error_rate = 0;
fprintf('break-even error rate %.1f%%\n', 100*(hum(a) - bld(z))/(a.volume*a.auto_share*a.error_eur));
m = a; m.error_rate = 1 - 20/36; m.auto_share = 1;
fprintf('ch14 model answering all: built %.0f against people %.0f\n', bld(m), hum(m));
m.auto_share = 0.70;
fprintf('ch14 model at 70%% automatic: built %.0f\n', bld(m));
t = a; t.eur_in = 20*a.eur_in; t.eur_out = 20*a.eur_out;
fprintf('model calls at 20x prices %.0f\n', a.volume*a.calls*(t.tok_in*t.eur_in + t.tok_out*t.eur_out)/1e6);
k_ = 16; n_ = 36; p_ = k_/n_; z_ = 1.959964;
c_ = (p_ + z_^2/(2*n_))/(1 + z_^2/n_); h_ = z_*sqrt(p_*(1-p_)/n_ + z_^2/(4*n_^2))/(1 + z_^2/n_);
fprintf('Wilson 16/36: %.1f%% to %.1f%%\n', 100*(c_-h_), 100*(c_+h_));

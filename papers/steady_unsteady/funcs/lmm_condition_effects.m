function S = lmm_condition_effects(values,names)
% Fit one random-intercept LMM per frequency to the supplied paired measures.
% Return condition contrasts, confidence intervals, t statistics and p values.
[nFreq, nSub, nSes] = size(values);
pairs = nchoosek(1:nSes, 2);
nPair = size(pairs, 1);
coding = [zeros(1, nSes-1); eye(nSes-1)];
subject = categorical(repmat((1:nSub)', nSes, 1));
condition = repelem((1:nSes)', nSub);
T = table(zeros(nSub*nSes, 1), subject, 'VariableNames', {'Value', 'Subject'});
for j = 2:nSes
    T.(sprintf('C%d', j)) = double(condition == j);
end
terms = arrayfun(@(j) sprintf('C%d', j), 2:nSes, 'UniformOutput', false);
formula = ['Value ~ 1 + ' strjoin(terms, ' + ') ' + (1|Subject)'];

S.freq = (1:nFreq)';
S.nSub = nSub;
S.session_names = names;
S.pairs = pairs;
S.formula = formula;
S.estimate = zeros(nFreq, nPair);
S.se = S.estimate;
S.t = S.estimate;
S.df = S.estimate;
S.p = S.estimate;
S.ci = zeros(nFreq, nPair, 2);
S.omnibus_p = zeros(nFreq, 1);
for ip = 1:nPair
    S.contrast_names{ip} = [names{pairs(ip, 2)} '_minus_' names{pairs(ip, 1)}];
end

for i = 1:nFreq
    T.Value = reshape(values(i, :, :), [], 1);
    model = fitlme(T, formula, 'FitMethod', 'REML');
    beta = fixedEffects(model);
    covariance = model.CoefficientCovariance;
    H = [zeros(nSes-1, 1) eye(nSes-1)];
    S.omnibus_p(i) = coefTest(model, H, zeros(nSes-1, 1), 'DFMethod', 'satterthwaite');
    for ip = 1:nPair
        h = [0 coding(pairs(ip, 2), :) - coding(pairs(ip, 1), :)];
        [p, ~, ~, df] = coefTest(model, h, 0, 'DFMethod', 'satterthwaite');
        estimate = h*beta;
        se = sqrt(h*covariance*h');
        S.estimate(i, ip) = estimate;
        S.se(i, ip) = se;
        S.t(i, ip) = estimate/se;
        S.df(i, ip) = df;
        S.p(i, ip) = p;
        S.ci(i, ip, :) = estimate + tinv([.025 .975], df)*se;
    end
    if mod(i, 50) == 0
        fprintf('LMM estimates: %d/%d bins\n', i, nFreq);
    end
end
end

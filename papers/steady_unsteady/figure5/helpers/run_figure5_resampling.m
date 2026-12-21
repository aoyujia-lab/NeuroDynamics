function run_figure5_resampling(paths,section)
% Statistics for the submission panels conditional on held-out predictions.
B = 10000;
if section == "identification"
    identification(paths,B);
    return;
end
P = tsv(paths.main,"classification_predictions");
FD = tsv(paths.main,"A_mean_FD_LOSO_predictions");
FD.TrueCondition = FD.Condition;
cohort = unique(P.Subject);
[W,signs] = figure5_resample_design(numel(cohort),B);
[A,pairs,metrics] = classification(P,FD,cohort,W,signs);
if section == "main" || section == "classification"
    save_table(A,paths.main,"A_classification_estimates");
    save_table(pairs,paths.main,"A_classification_signflip");
    if section == "main", identification(paths,B); end
else
    keep = startsWith(pairs.Family,"PSD band pairs | ") & pairs.Metric~="Accuracy";
    T = pairs(keep,:);
    one = replace(T.Metric," AUC","");
    first = zeros(height(T),1);
    second = first;
    for k = 1:height(T)
        match = A.Metric==T.Metric(k);
        first(k) = A.Estimate(match & A.Model==T.Model(k));
        second(k) = A.Estimate(match & A.Model==T.Reference(k));
    end
    R = table(repmat("UESTC PSD",height(T),1),one,T.Model,T.Reference,first,second, ...
        T.Difference,T.CI95_Low,T.CI95_High,T.p_signflip,T.q_BH,T.n, ...
        'VariableNames',{'Dataset','Condition','Feature1','Feature2','AUC1','AUC2', ...
        'DeltaAUC','CI_low','CI_high','p','q','nSubjects'});
    save_table(R,paths.supplement,"auc_pairwise_statistics");
    replication(paths,B,metrics);
    if isfile(fullfile(paths.main,'behavior_alpha_predictions.tsv'))
        reaction_time(paths,W,cohort);
    end
end
end

function [A,T,V] = classification(P,FD,cohort,W,signs)
bands = ["0.083 Hz","0.125 Hz","0.01-0.04 Hz","0.0625-0.25 Hz"];
models = ["Mean FD baseline",bands];
conditions = ["Rest","Steady","Unsteady"];
outcomes = ["Macro AUC",conditions+" AUC","Accuracy"];
n = numel(cohort);
result = cell(numel(models),numel(outcomes));
rows = cell(0,6);
viz = cell(0,9);
for m = 1:numel(models)
    if m==1, D=FD; else, D=P(P.Band==models(m),:); end
    kernels = auc_kernels(D,conditions,cohort);
    for j = 1:numel(kernels)
        result{m,j} = auc_summary(kernels{j},W);
    end
    correct = accumarray(indexed(D.Subject,cohort),double(D.TrueCondition==D.PredictedCondition),[n 1],@mean,NaN);
    assert(all(isfinite(correct)),'Missing held-out participant accuracy.');
    result{m,end} = summary(mean(correct),W*correct/n,correct);
    for j = 1:numel(outcomes)
        S = result{m,j};
        ci = interval(S.boot);
        rows(end+1,:) = {models(m),outcomes(j),S.point,ci(1),ci(2),n}; %#ok<AGROW>
        if m==1, continue; end
        condition = erase(outcomes(j)," AUC");
        metric = "AUC";
        if j==numel(outcomes), condition="Overall"; metric="Accuracy"; end
        viz(end+1,:) = {"UESTC PSD",models(m),condition,metric,"LOSO",n,S.point,ci(1),ci(2)}; %#ok<AGROW>
    end
end
A = cell2table(rows,'VariableNames',{'Model','Metric','Estimate','CI95_Low','CI95_High','n'});
rows = cell(0,10);
for m = 2:numel(models)
    for j = 1:numel(outcomes)
        rows(end+1,:) = contrast(models(m),models(1),outcomes(j),"PSD vs mean FD | "+outcomes(j), ...
            result{m,j},result{1,j},signs); %#ok<AGROW>
    end
end
for m = 2:numel(models)-1
    for k = m+1:numel(models)
        for j = 1:numel(outcomes)
            rows(end+1,:) = contrast(models(k),models(m),outcomes(j),"PSD band pairs | "+outcomes(j), ...
                result{k,j},result{m,j},signs); %#ok<AGROW>
        end
    end
end
T = comparison_table(rows);
V = metric_table(viz);
end

function identification(paths,B)
D = tsv(paths.main,"HZNU_identification_subjects");
R = tsv(paths.main,"HZNU_identification_runpairs");
cohort = unique(D.Subject);
n = numel(cohort);
[W,signs] = figure5_resample_design(n,B);
omit = ones(n)-eye(n);
models = ["PSD","GLM"];
rows = cell(0,6);
for m = 1:2
    sub = D(D.Feature==models(m),:);
    [~,~,pair] = unique([sub.ReferenceRun sub.QueryRun],'rows');
    y = nan(n,max(pair));
    cols = sub2ind(size(y),indexed(sub.Subject,cohort),pair);
    assert(numel(unique(cols))==numel(cols),'Duplicated identification decision.');
    y(cols) = sub.Correct;
    valid = double(isfinite(y));
    z = y;
    z(~isfinite(z)) = 0;
    observed = mean(mean(y,1,'omitnan'));
    boot = mean((W*z)./(W*valid),2);
    delete_one = mean((omit*z)./(omit*valid),2);
    results(m) = summary(observed,boot,n*observed-(n-1)*delete_one); %#ok<AGROW>
    pairs = R(R.Feature==models(m),:);
    assert(abs(observed-mean(pairs.Accuracy))<1e-12,'Run-pair and participant outcomes disagree.');
    ci = interval(boot);
    rows(end+1,:) = {models(m),observed,ci(1),ci(2),mean(pairs.Chance),height(pairs)}; %#ok<AGROW>
end
T = cell2table(rows,'VariableNames',{'Model','Accuracy','CI95_Low','CI95_High','Nominal_chance','Ordered_run_pairs'});
save_table(T,paths.main,"C_identification_estimates");
test = contrast("GLM","PSD","Accuracy","GLM vs task-band PSD",results(2),results(1),signs);
save_table(comparison_table(test),paths.main,"C_identification_signflip");
end

function reaction_time(paths,W,cohort)
% Fixed-alpha sensitivity curves are descriptive. Figure 5B reads the
% separately fitted nested RT predictions and their comparison table.
alpha = tsv(paths.main,"behavior_alpha_predictions");
features = unique(alpha.Feature,'stable');
n = numel(cohort);
rows = cell(0,6);
for f = 1:numel(features)
    D = alpha(alpha.Feature==features(f),:);
    for a = unique(D.Alpha)'
        pred = D(D.Alpha==a,:);
        [found,order] = ismember(cohort,pred.Subject);
        assert(all(found) && height(pred)==n,'Missing or duplicated alpha predictions.');
        y = pred.ObservedRT(order);
        err = (y-pred.PredictedRT(order)).^2;
        sst = mean((y-mean(y)).^2);
        boot_sst = W*y.^2/n-(W*y/n).^2;
        ci = interval(1-(W*err/n)./boot_sst);
        rows(end+1,:) = {features(f),a,1-mean(err)/sst,ci(1),ci(2),n}; %#ok<AGROW>
    end
end
T = cell2table(rows,'VariableNames',{'Feature','Alpha','Q2','CI95_Low','CI95_High','n'});
save_table(T,paths.main,"Supplement_RT_alpha_estimates");
end

function replication(paths,B,V)
P = tsv(paths.supplement,"replication_predictions");
features = unique(P.Feature,'stable');
family = "Replication macro-AUC comparisons";
rows = cell(0,5);
test = cell(0,10);
labels = ["Macro","Rest","Task"];
for f = 1:numel(features)
    D = P(P.Feature==features(f),:);
    cohort = unique(D.Subject);
    n = numel(cohort);
    [W,signs] = figure5_resample_design(n,B);
    kernels = auc_kernels(D,labels(2:end),cohort);
    for j = 1:numel(labels)
        S = auc_summary(kernels{j},W);
        c = interval(S.boot);
        V(end+1,:) = {"Replication PSD",features(f),labels(j),"AUC","LOSO",n,S.point,c(1),c(2)}; %#ok<AGROW>
        if j==1
            rows(end+1,:) = {features(f),S.point,c(1),c(2),n}; %#ok<AGROW>
            test(end+1,:) = contrast(features(f),"Chance AUC (0.5)","Macro AUC",family, ...
                S,summary(.5,.5,.5),signs); %#ok<AGROW>
            if startsWith(features(f),"ZJU")
                if exist('reference','var')
                    assert(isequal(cohort,zju_cohort),'ZJU features differ in participant alignment.');
                    test(end+1,:) = contrast(reference_name,features(f),"Macro AUC",family,reference,S,signs); %#ok<AGROW>
                else
                    reference = S;
                    reference_name = features(f);
                    zju_cohort = cohort;
                end
            end
        end
    end
end
T = cell2table(rows,'VariableNames',{'Feature','MacroAUC','CI95_Low','CI95_High','n'});
save_table(T,paths.supplement,"Supplement_replication_AUC_estimates");
save_table(comparison_table(test),paths.supplement,"Supplement_replication_AUC_signflip");
save_table(V,paths.supplement,"classification_metrics");
end

function K = auc_kernels(P,classes,cohort)
n = numel(cohort);
k = numel(classes);
rows = sub2ind([n k],indexed(P.Subject,cohort),indexed(P.TrueCondition,classes));
assert(numel(unique(rows))==n*k && numel(rows)==n*k,'Every subject must have exactly one score per class.');
K = cell(1,k+1);
for pos = 1:k
    score = nan(n,k);
    score(rows) = P.("Score_"+classes(pos));
    assert(all(isfinite(score),'all'),'AUC score is missing or nonfinite.');
    matrix = zeros(n);
    for neg = setdiff(1:k,pos)
        distance = score(:,pos)-score(:,neg)';
        matrix = matrix + ((distance>0)+.5*(distance==0))/(k-1);
    end
    K{pos+1} = matrix;
end
K{1} = mean(cat(3,K{2:end}),3);
end

function idx = indexed(value,labels)
[found,idx] = ismember(value,labels);
assert(all(found),'Input contains an unexpected row label.');
end

function S = auc_summary(K,W)
n = size(K,1);
total = sum(K,'all');
estimate = total/n^2;
deleted = (total-sum(K,1)'-sum(K,2)+diag(K))/(n-1)^2;
S = summary(estimate,sum((W*K).*W,2)/n^2,n*estimate-(n-1)*deleted);
end

function S = summary(point,boot,influence)
S = struct('point',point,'boot',boot,'influence',influence);
end

function row = contrast(model,reference,metric,family,A,B,signs)
effect = A.influence-B.influence;
% The jackknife influence values describe subject variability. Center them
% on the displayed difference to retain the original point estimand.
effect = effect-mean(effect)+(A.point-B.point);
ci = interval(A.boot-B.boot);
p = (1+nnz(abs(signs*effect)>=abs(sum(effect))-1e-12))/(size(signs,1)+1);
row = {model,reference,metric,family,A.point-B.point,ci(1),ci(2),p,numel(effect),size(signs,1)};
end

function bounds = interval(samples)
% Linear percentile interpolation at (n-1)*p+1, as in the submitted analysis.
v = sort(samples);
rank = 1+(numel(v)-1)*[.025 .975];
lo = floor(rank);
hi = ceil(rank);
bounds = reshape(v(lo),1,[]).*(hi-rank)+reshape(v(hi),1,[]).*(rank-lo);
same = lo==hi;
bounds(same) = v(lo(same));
end

function T = comparison_table(rows)
T = cell2table(rows,'VariableNames',{'Model','Reference','Metric','Family','Difference', ...
    'CI95_Low','CI95_High','p_signflip','n','Draws'});
T.q_BH = nan(height(T),1);
for family = unique(T.Family)'
    use = T.Family==family;
    [p,order] = sort(T.p_signflip(use));
    n = numel(p);
    q = min(flipud(cummin(flipud(p.*n./(1:n)'))),1);
    q(order) = q;
    T.q_BH(use) = q;
end
end

function T = metric_table(rows)
T = cell2table(rows,'VariableNames',{'Dataset','Feature','Condition','Metric','CV', ...
    'nSubjects','Estimate','CI_low','CI_high'});
end

function T = tsv(directory,stem)
T = readtable(fullfile(directory,stem+".tsv"),'FileType','text','Delimiter','\t','TextType','string');
end

function save_table(T,directory,stem)
writetable(T,fullfile(directory,stem+".tsv"),'FileType','text','Delimiter','\t');
end

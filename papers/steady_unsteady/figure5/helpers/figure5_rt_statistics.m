function figure5_rt_statistics(R,P,paths,options,incremental,condition)
if nargin<5, incremental=false; end
if nargin<6, condition="Steady"; end
condition=string(condition);
assert(isscalar(condition) && any(condition==["Steady","Unsteady"]));
unsteady=condition=="Unsteady";
assert(~(incremental && unsteady),'Incremental models apply to Table S1 only.');
task=1+double(unsteady);
if unsteady
    out=fullfile(paths.supplement,'Unsteady_RT');
    folder=fullfile(paths.checkpoints,'unsteady_rt');
    env='STEADY_UNSTEADY_RT_COVARIATES_FILE_UNSTEADY';
else
    out=fullfile(paths.supplement,'Confound_baseline');
    folder=fullfile(paths.checkpoints,'nested_alpha_lambda_path_refit');
    env='STEADY_UNSTEADY_RT_COVARIATES_FILE';
end
if ~isfolder(out), mkdir(out); end
subjects=string(R.subjects(:)); y=R.rt(:,task);
% Never reuse the rounded output TSV as an implicit checkpoint input.
source=getenv(env);
if ~isempty(source)
    assert(isfile(source),'Missing configured RT covariates: %s',source);
    T=readtable(source,'FileType','text','Delimiter','\t','TextType','string');
    assert(numel(unique(T.Subject))==height(T),'Duplicate baseline participant IDs.');
    [found,order]=ismember(subjects,T.Subject);
    assert(all(found)); T=T(order,:);
else
    if ~isfile(fullfile(P.results.input_revision,'mean_FD_supplement','FD_subject_values.tsv'))
        uestc_mean_fd(P,R.config,false);
    end
    T=confound_inputs(P,subjects,y,condition);
end
X=[T.Age_years T.Male_1_female_0 T.(condition+"_mean_FD_mm") T.(condition+"_accuracy")]';
assert(all(isfinite(X),'all'),'Confound inputs must be finite.');
F=params_figure5(R.config);
indices=F.rt_feature_indices;
names=string(R.settings.feature_names(indices))';
labels=["Confound baseline";names];
features=reshape(R.features(indices),1,[]);
n=numel(y); k=numel(labels);
pred=zeros(n,k); alpha=pred; lambda=pred; ratio=pred;

if incremental
    % Table S1 uses the same folds and penalty grid, with four extra predictors.
    folder=fullfile(paths.checkpoints,'incremental_rt');
    out=fullfile(paths.supplement,'Incremental_RT');
    if ~isfolder(out), mkdir(out); end
end
if ~isfolder(folder), mkdir(folder); end
% Each checkpoint includes the input matrix and all CV settings in its key.
for f=1:k
    if f==1
        input=X';
    else
        input=features{f-1}(:,:,task)';
        if incremental, input=[X' input]; end
    end
    model_pred=zeros(n,1); model_alpha=model_pred;
    model_lambda=model_pred; model_ratio=model_pred;
    parfor (j=1:n,options.Workers)
        selection_key={2,{1,input,y,F.ml.enet_alpha_grid,F.ml.enet_repeat, ...
            F.ml.enet_kfold,F.ml.enet_seed,j},F.ml.enet_lambda_ratios};
        key={selection_key,'path_refit',F.rt_refit_reltol};
        filename=sprintf('model_%02d_fold_%02d.mat',f,j);
        value=figure5_checkpoint(fullfile(folder,filename),key,@() ...
            figure5_rt_nested_fold(input,y,j,F));
        model_pred(j)=value.predicted;
        model_alpha(j)=value.alpha; model_lambda(j)=value.lambda; model_ratio(j)=value.lambda_ratio;
    end
    pred(:,f)=model_pred; alpha(:,f)=model_alpha;
    lambda(:,f)=model_lambda; ratio(:,f)=model_ratio;
    fprintf('Nested RT model %s: %d/%d folds complete\n',labels(f),f,k);
end
if incremental
    report_increment(y,pred,labels,alpha,lambda,ratio,out);
    return
end
error=(y-pred).^2;
q2=1-sum(error,1)/sum((y-mean(y)).^2);
mse=mean(error,1);
stream=RandStream('mt19937ar','Seed',1);
draw=randi(stream,n,n,10000);
weights=full(sparse(draw(:),repelem((1:10000)',n),1,n,10000))/n;
boot_mse=weights'*error;
den=sum((y(draw)-mean(y(draw),1)).^2,1)';
boot_q2=1-boot_mse*n./den;
ci_mse=prctile(boot_mse,[2.5 97.5],1)';
ci_q2=prctile(boot_q2,[2.5 97.5],1)';
r=arrayfun(@(j)corr(y,pred(:,j)),1:k);
training_mean=(sum(y)-y)/(n-1);
heldout_q2=1-sum(error,1)/sum((y-training_mean).^2);
summary=table(labels,repmat(n,k,1),q2',ci_q2(:,1),ci_q2(:,2),heldout_q2', ...
    mse',ci_mse(:,1),ci_mse(:,2),r',median(alpha,1)', ...
    sum(abs(ratio-F.ml.enet_lambda_ratios(1))<1e-12,1)', ...
    'VariableNames',{'Model','N','Q2','Q2_CI95_Low','Q2_CI95_High','Q2_vs_LOSO_training_mean', ...
    'MSE_ms2','MSE_CI95_Low','MSE_CI95_High','PearsonR', ...
    'Median_SelectedAlpha','LambdaRatioLowerBoundCount'});
write(summary,out,'model_performance');
% Difference in held-out squared errors; sign flips are approximate because
% the outer training sets overlap. Feature-only vs confound is not incremental.
D=error(:,2:end)-error(:,1);
n_perm=options.Permutations;
A=paired_resampling(D',n_perm,20261206);
delta_q2=q2(2:end)-q2(1);
ci_q2=prctile(boot_q2(:,2:end)-boot_q2(:,1),[2.5 97.5],1)';
result=table(names,delta_q2',ci_q2(:,1),ci_q2(:,2),A.estimate,A.ci(:,1),A.ci(:,2), ...
    A.p_perm,spm_P_FDR(A.p_perm),'VariableNames',{'Model','Delta_Q2','Delta_Q2_CI95_Low','Delta_Q2_CI95_High', ...
    'Delta_MSE_ms2','Delta_MSE_CI95_Low','Delta_MSE_CI95_High', ...
    'p_signflip_fixed_predictions_approximate','q_BH_approximate'});
write(result,out,'comparison_vs_confound');
extra="Table S2 compares six Unsteady neural-only models with the Unsteady baseline.";
if ~unsteady
    extra="Steady has a separate exploratory PSD 0.125 versus GLM 0.125 comparison. Table S1 adds covariates.";
    % Separate, unadjusted exploratory PSD-versus-GLM contrast.
    focus=find(labels=="PSD 0.125"); references=find(labels=="GLM 0.125");
    D=error(:,references)-error(:,focus);
    A=paired_resampling(D',n_perm,20261206);
    ci=prctile(boot_q2(:,focus)-boot_q2(:,references),[2.5 97.5],1)';
    contrast=table(labels(focus),labels(references), ...
        (q2(focus)-q2(references))',ci(:,1),ci(:,2),A.estimate,A.p_perm, ...
        'VariableNames',{'Model','Reference','Delta_Q2','CI95_Low','CI95_High', ...
        'MSE_Reduction_ms2','p_signflip_approximate_uncorrected'});
    write(contrast,out,'PSD0125_pairwise_comparison');
end
[participant,model]=ndgrid(1:n,1:k);
write(table(subjects(participant(:)),labels(model(:)),y(participant(:)),pred(:),error(:),alpha(:),lambda(:),ratio(:), ...
    'VariableNames',{'Subject','Model','Observed_RT_ms','Predicted_RT_ms','Squared_Error','SelectedAlpha','SelectedLambda', ...
    'SelectedLambdaRatio'}),out,'predictions');
write(T,out,'baseline_input_variables');
writelines(["Feature-only PSD and GLM models; the four confounds form a separate baseline."; ...
    "Each outer LOSO training set selects alpha and relative lambda jointly by ten repeats of ten-fold inner CV."; ...
    "Alpha: 0.05 to 1.00 in steps of 0.05; lambda/lambda_max: 0.0001 to 1, 100 log-spaced values."; ...
    "Predictor scaling is fitted separately within each inner training fold and again on the outer training set."; ...
    sprintf("Outer refits follow the lambda path down to the selected value (RelTol = %.0e).",F.rt_refit_reltol); ...
    "Bootstrap percentile intervals condition on fixed held-out predictions and do not include model refitting."; ...
    "Fixed-prediction loss sign flips are approximate because outer LOSO training sets overlap."; ...
    sprintf("Each paired comparison uses %d sign flips. BH correction spans the %d model-versus-confound comparisons.",n_perm,numel(names)); ...
    extra; ...
    "Inspect LambdaRatioLowerBoundCount before making inference; grid-boundary selections can require an expanded grid."],fullfile(out,'methods.txt'));
end

function T=confound_inputs(P,subjects,y,condition)
book=project_location('STEADY_UNSTEADY_DEMOGRAPHICS_FILE', ...
    fullfile(P.data.root,'实验与被试','被试表.xlsx'));
data=readcell(book,'Sheet',1);
id=cellfun(@(x) isnumeric(x) && isscalar(x) && isfinite(x),data(:,1));
raw_id=cell2mat(data(id,1));
codes=regexp(cellstr(subjects),'^sub-(?:chensteady)?(\d+)','tokens','once');
assert(all(~cellfun(@isempty,codes)) && numel(unique(raw_id))==numel(raw_id));
participant=cellfun(@(x) str2double(x{1}),codes);
[found,order]=ismember(participant,raw_id);
assert(all(found));
raw=data(id,:);
age=cell2mat(raw(order,4));
sex=string(raw(order,5));
assert(all(ismember(sex,["男","女"])));
fd_file=fullfile(P.results.input_revision,'mean_FD_supplement','FD_subject_values.tsv');
fd=readtable(fd_file,'FileType','text','Delimiter','\t','TextType','string');
fd=fd(fd.Condition==condition,:);
[found,order]=ismember(subjects,fd.Subject);
assert(all(found) && numel(unique(fd.Subject))==height(fd));
accuracy=zeros(numel(subjects),1);
for i=1:numel(subjects)
    field=lower(condition)+"_behavior";
    file=sprintf('sub-%02d_%s.mat',participant(i),lower(condition));
    S=load(fullfile(P.data.behav,file),field);
    trials=S.(field);
    correct=trials(:,2)==1;
    assert(abs(mean(trials(correct,3))-y(i))<1e-8);
    accuracy(i)=mean(correct);
end
T=table(subjects,age,double(sex=="男"),fd.MeanFD_mm(order),accuracy, ...
    'VariableNames',{'Subject','Age_years','Male_1_female_0',char(condition+"_mean_FD_mm"),char(condition+"_accuracy")});
end

function write(T,out,stem)
writetable(T,fullfile(out,[stem '.tsv']),'FileType','text','Delimiter','\t');
end

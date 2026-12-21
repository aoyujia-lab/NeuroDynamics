function figure5_fit_fd_baseline(P,C,out)
% Hold out all three scans of a participant while classifying by mean FD.
aux = fullfile(P.results.input_revision,'mean_FD_supplement');
cache = fullfile(aux,'FD_PSD_results.mat');
if ~isfile(cache)
    uestc_mean_fd(P,C,false);
end
D = load(cache,'mean_fd','subject_names','conditions');
assert(isequal(D.conditions,{'Rest','Steady','Unsteady'}) && ...
    all(isfinite(D.mean_fd),'all'),'Mean FD cache has an invalid scan layout.');
psd = readtable(fullfile(out,'classification_predictions.tsv'),'FileType','text','Delimiter','\t','TextType','string');
subjects = unique(psd.Subject,'stable');
[found,order] = ismember(subjects,string(D.subject_names));
assert(all(found) && numel(subjects)==numel(D.subject_names),'FD and PSD must use the same cohort.');
fd = D.mean_fd(order,:);
n = numel(subjects);
participant = repmat((1:n)',3,1);
condition = repelem((1:3)',n);
value = fd(:);
prediction = zeros(size(condition));
scores = zeros(numel(condition),3);
learner='svm';
for fold = 1:n
    test = participant==fold;
    train = value(~test);
    center = mean(train);
    scale = std(train);
    assert(scale>0,'Mean FD has no training-fold variation.');
    model = fitcecoc((train-center)/scale,condition(~test),'Learners',learner, ...
        'Coding','onevsone','ClassNames',1:3);
    [prediction(test),scores(test,:)] = predict(model,(value(test)-center)/scale);
end
conditions = string(D.conditions(:));
T = table(subjects(participant),conditions(condition),value,conditions(prediction), ...
    scores(:,1),scores(:,2),scores(:,3), ...
    'VariableNames',{'Subject','Condition','MeanFD_mm','PredictedCondition','Score_Rest','Score_Steady','Score_Unsteady'});
writetable(T,fullfile(out,'A_mean_FD_LOSO_predictions.tsv'),'FileType','text','Delimiter','\t');
end

function export_figure5_alpha(R,paths,options)
% Export all fixed-alpha predictions to the manuscript statistics stage.
F = params_figure5(R.config);
alpha = F.alpha_sensitivity_grid;
folder = fullfile(paths.checkpoints,'alpha_sweep_repeat_minimum');
sweep_figure5_alpha(R,F,folder,options.Workers);
subjects = string(R.subjects(:));
actual = R.rt(:,1);
n = numel(subjects);
rows = cell(numel(F.rt_feature_indices)*numel(alpha),1);
index = 0;
for feature = F.rt_feature_indices
    for a = 1:numel(alpha)
        input = load(fullfile(folder,sprintf('alpha_%02d_feature_%d.mat',a,feature)),'record');
        assert(abs(input.record.alpha-alpha(a))<1e-12,'Alpha checkpoint does not match the manuscript grid.');
        index = index+1;
        rows{index} = table(subjects,repmat(string(R.settings.feature_names{feature}),n,1), ...
            repmat(alpha(a),n,1),actual,input.record.prediction(:), ...
            'VariableNames',{'Subject','Feature','Alpha','ObservedRT','PredictedRT'});
    end
end
writetable(vertcat(rows{:}),fullfile(paths.main,'behavior_alpha_predictions.tsv'), ...
    'FileType','text','Delimiter','\t');
end

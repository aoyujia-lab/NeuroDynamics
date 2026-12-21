function R = calc_rt(P, C)
% CALC_RT Compute RT summary statistics for steady and unsteady tasks.
%
% RT metrics are computed on correct trials only.
% ACC is computed on all trials.

behavior_path = P.data.behav;
steady_files = dir(fullfile(behavior_path, '*_steady*'));
unsteady_files = dir(fullfile(behavior_path, '*_unsteady*'));

steady_ids = extractBefore(string({steady_files.name}),'_steady');
unsteady_ids = extractBefore(string({unsteady_files.name}),'_unsteady');
[present,order] = ismember(steady_ids,unsteady_ids);
assert(all(present) && numel(unique(steady_ids))==numel(steady_ids) && ...
    numel(unsteady_ids)==numel(steady_ids) && numel(unique(unsteady_ids))==numel(unsteady_ids), ...
    'Steady and Unsteady behavior files must match one-to-one by participant.');
unsteady_files = unsteady_files(order);

[steady_files,keep] = uestc_cohort(steady_files,C);
unsteady_files = unsteady_files(keep);

nSubj = numel(steady_files);

for isubj = 1:nSubj
    steady_data = load(fullfile(behavior_path, steady_files(isubj).name), 'steady_behavior');
    unsteady_data = load(fullfile(behavior_path, unsteady_files(isubj).name), 'unsteady_behavior');

    steady_behavior = steady_data.steady_behavior;
    unsteady_behavior = unsteady_data.unsteady_behavior;

    % ACC on all trials
    R.steady.acc(isubj, 1) = mean(steady_behavior(:, 2) == 1);
    R.unsteady.acc(isubj, 1) = mean(unsteady_behavior(:, 2) == 1);

    % correct trials only for RT analyses
    steady_correct = steady_behavior(steady_behavior(:, 2) == 1, :);
    unsteady_correct = unsteady_behavior(unsteady_behavior(:, 2) == 1, :);

    R.steady.all.mean(isubj,1)=mean(steady_correct(isfinite(steady_correct(:,3)),3));
    R.unsteady.all.mean(isubj,1)=mean(unsteady_correct(isfinite(unsteady_correct(:,3)),3));
end
end

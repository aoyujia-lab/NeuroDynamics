function sweep_figure5_alpha(R,F,checkpoint_dir,n_workers)
% Refit the displayed Steady RT models on the fixed-alpha grid.
if ~isfolder(checkpoint_dir), mkdir(checkpoint_dir); end
alpha = F.alpha_sensitivity_grid;
[alpha_rows,feature_rows] = ndgrid(1:numel(alpha),F.rt_feature_indices);
paths = arrayfun(@(a,f) fullfile(checkpoint_dir,sprintf('alpha_%02d_feature_%d.mat',a,f)), ...
    alpha_rows,feature_rows,'UniformOutput',false);
figure5_checkpoint(fullfile(checkpoint_dir,'inputs.mat'), ...
    {1,R.subjects,R.features,R.rt(:,1),alpha,F.ml},@() true);
C = R.config;
C.ml = F.ml;
pending = find(~cellfun(@isfile,paths));
if isempty(pending), return; end
C.ml.enet_n_workers = 0;
features = R.features;
actual = R.rt(:,1);
if n_workers>0 && isa(gcp('nocreate'),'parallel.ThreadPool')
    pool = gcp('nocreate');
    futures = parallel.FevalFuture.empty;
    for index = reshape(pending,1,[])
        feature = feature_rows(index);
        value = alpha(alpha_rows(index));
        futures(end+1) = parfeval(pool,@fit_alpha,1,features{feature}(:,:,1),actual,C,value,''); %#ok<AGROW>
    end
    for j = 1:numel(futures)
        [completed,model] = fetchNext(futures);
        index = pending(completed);
        save_checkpoint(paths{index},model,alpha(alpha_rows(index)));
    end
    return;
end
parfor (j=1:numel(pending),n_workers)
    index = pending(j);
    feature = feature_rows(index);
    a = alpha_rows(index);
    folds = fullfile(checkpoint_dir,sprintf('folds_%02d_%d',a,feature));
    model = fit_alpha(features{feature}(:,:,1),actual,C,alpha(a),folds);
    save_checkpoint(paths{index},model,alpha(a));
end
end

function model = fit_alpha(X,y,C,alpha,folds)
C.ml.enet_alpha_grid = alpha;
C.ml.enet_checkpoint_dir = folds;
model = predict_behavior_psd_elasticnet(X,y,[],C);
end

function save_checkpoint(path,model,alpha)
record = struct('alpha',alpha,'prediction',model.pred.enet, ...
    'q2',model.eval.Q2_enet,'mse',model.eval.mse_enet,'r',model.eval.r_enet);
temp = [tempname(fileparts(path)) '.mat'];
save(temp,'record','-v7');
[ok,msg] = movefile(temp,path,'f');
assert(ok,'%s',msg);
end

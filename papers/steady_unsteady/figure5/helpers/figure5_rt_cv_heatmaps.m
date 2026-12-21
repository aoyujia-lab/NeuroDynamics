function figure5_rt_cv_heatmaps(R,paths,options)
%% Setup
out=fullfile(paths.supplement,'RT_CV_heatmaps');
panels=fullfile(paths.panel_root,'Figure5','Supplement','RT_CV_heatmaps');
if ~isfolder(out), mkdir(out); end
features = 1:numel(R.features);
names = R.settings.feature_names(features);
y = R.rt(:,1);
fold_counts = 5:20;
alphas = .05:.05:1;
n_inner_repeats = 10;
seed = 1;

%% Analysis
% Use the same original fixed-alpha procedure as the primary analysis.
n = numel(y);
n_features = numel(features);
q2 = nan(numel(fold_counts),numel(alphas),n_features);
predictions = nan(n,numel(fold_counts),numel(alphas),n_features);
for k = 1:numel(fold_counts)
    for feature = 1:n_features
        for a = 1:numel(alphas)
            C=R.config;
            C.ml=R.settings.ml;
            C.ml.enet_kfold=fold_counts(k);
            C.ml.enet_repeat=n_inner_repeats;
            C.ml.enet_seed=seed;
            C.ml.enet_alpha_grid=alphas(a);
            C.ml.enet_use_cov_as_features=false;
            C.ml.enet_n_workers=options.Workers;
            folder=fullfile(paths.checkpoints,'rt_heatmaps', ...
                sprintf('k_%02d_feature_%d_alpha_%02d',fold_counts(k),features(feature),a));
            C.ml.enet_checkpoint_dir=fullfile(folder,'outer_folds');
            X=R.features{features(feature)}(:,:,1);
            key={1,X,y,rmfield(C.ml,{'enet_n_workers','enet_checkpoint_dir'})};
            model=figure5_checkpoint(fullfile(folder,'model.mat'),key, ...
                @() predict_behavior_psd_elasticnet(X,y,[],C));
            predictions(:,k,a,feature)=model.pred.enet;
            q2(k,a,feature)=model.eval.Q2_enet;
        end
    end
    fprintf('Inner folds %d completed\n',fold_counts(k));
end
save(fullfile(out,'rt_cv_heatmap_results.mat'),'q2','predictions','fold_counts', ...
    'alphas','names','features','seed','n_inner_repeats','-v7.3');
rows = cell(numel(fold_counts)*numel(alphas)*n_features,4);
index = 0;
for feature = 1:n_features
    for k = 1:numel(fold_counts)
        for a = 1:numel(alphas)
            index = index+1;
            rows(index,:) = {names{feature},fold_counts(k),alphas(a),q2(k,a,feature)};
        end
    end
end
T = cell2table(rows,'VariableNames',{'Feature','InnerFolds','Alpha','Q2'});
writetable(T,fullfile(out,'rt_cv_heatmap_values.tsv'),'FileType','text','Delimiter','\t');
max_rows = cell(numel(fold_counts)*n_features,4);
index = 0;
for feature = 1:n_features
    for k = 1:numel(fold_counts)
        [value,best_alpha] = max(q2(k,:,feature));
        index = index+1;
        max_rows(index,:) = {names{feature},fold_counts(k),alphas(best_alpha),value};
    end
end
Tmax = cell2table(max_rows,'VariableNames',{'Feature','InnerFolds','BestAlpha','MaxQ2'});
writetable(Tmax,fullfile(out,'rt_cv_exploratory_maxima.tsv'),'FileType','text','Delimiter','\t');

%% Visualization
if ~options.Plot, return; end
if ~isfolder(panels), mkdir(panels); end
limits = [min(q2,[],'all') max(q2,[],'all')];
for feature = 1:n_features
    fig = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 7.2 5.5]);
    ax = axes(fig,'Position',[.16 .17 .69 .76],'FontName','Arial','FontSize',6, ...
        'LineWidth',.55,'TickDir','out');
    imagesc(ax,alphas,fold_counts,q2(:,:,feature));
    set(ax,'YDir','normal','XTick',.1:.2:.9,'YTick',5:3:20);
    clim(ax,limits);
    colormap(ax,parula(256));
    xlabel(ax,'Elastic net \alpha','FontSize',6.5);
    ylabel(ax,'Inner CV folds','FontSize',6.5);
    cb = colorbar(ax); cb.Label.String = 'Q^2'; cb.FontSize = 6;
    set(fig,'PaperUnits','centimeters','PaperPosition',[0 0 7.2 5.5], ...
        'PaperSize',[7.2 5.5],'PaperPositionMode','manual');
    print(fig,fullfile(panels,sprintf('RT_CV_heatmap_feature_%d.png',features(feature))),'-dpng','-r600');
    close(fig);
end
end

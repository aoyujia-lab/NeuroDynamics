function draw_figure5_panels(paths,stage,section)
% Render the primary and supplementary panels from generated tables.
main = paths.main;
supp = paths.supplement;
out = fullfile(stage,'Figure5');
if ~isfolder(out), mkdir(out); end
S = panel_style();
gray = S.colors(1,:); blue = S.hrf_colors(1,:); orange = S.hrf_colors(2,:);
bands = ["0.083 Hz","0.125 Hz","0.01-0.04 Hz","0.0625-0.25 Hz"];
band_labels = replace(bands,'-','–');
classes = ["Rest","Steady","Unsteady"];
features = ["PSD 0.083","PSD 0.125","PSD 0.01-0.04","PSD broad","GLM 0.083","GLM 0.125"];
pretty = ["PSD 0.083 Hz","PSD 0.125 Hz","PSD 0.01–0.04 Hz","PSD 0.0625–0.25 Hz","GLM 0.083 Hz","GLM 0.125 Hz"];

if section == "main"
    out = fullfile(stage,'Figure5','Main','UESTC_HZNU');
    forest_width = 214 * 2.54 / 72;
    auc_vertical = [.1964 .7635];
    rt_vertical = [.3185 .5686];
    models = ["Mean FD baseline", bands];
    auc = tsv(main,'A_classification_estimates');
    pt = tsv(main,'A_classification_signflip');
    pt = pt(pt.Reference=="Mean FD baseline",:);
    B = select(auc,'Model',models,'Metric',"Macro AUC");
    q = [1;select(pt,'Model',bands,'Metric',"Macro AUC").q_BH];
    forest(out,"A_macro_AUC",[forest_width 2.74],B.Estimate,B.CI95_Low,B.CI95_High,replace(models,'-','–'), ...
        [gray;blue;blue;gray;gray],q,.5,[.4 1.01],[.4 .5 .75 1],'Macro-AUC',false,auc_vertical);

    matrix = nan(numel(models),numel(classes)); q = ones(size(matrix));
    for c = 1:3
        rows = select(auc,'Model',models,'Metric',classes(c)+" AUC");
        matrix(:,c) = rows.Estimate;
        q(2:end,c) = select(pt,'Model',bands,'Metric',classes(c)+" AUC").q_BH;
    end
    map = interp1([0 1],[.94 .96 .98; .13 .31 .58],linspace(0,1,256));
    [f,ax] = canvas([7.70 2.75],[.27 .20 .72 .76]);
    imagesc(ax,matrix,[.35 1]); colormap(ax,map);
    format_grid(ax,replace(models,'-','–'),classes);
    for i = 1:numel(models)
        for j = 1:3
            ink = S.ink;
            if matrix(i,j)>.83, ink = [1 1 1]; end
            text(ax,j,i,sprintf('%.3f %s',matrix(i,j),stars(q(i,j))), ...
                'HorizontalAlignment','center','FontSize',S.annotation,'Color',ink);
        end
    end
    save_part(f,out,"A_condition_AUC",[7.70 2.75]);

    rt_folder = fullfile(supp,'Confound_baseline');
    rt = tsv(rt_folder,'model_performance');
    [found,order] = ismember(["Confound baseline",features],rt.Model);
    assert(all(found),'Missing nested RT model.');
    rt = rt(order,:);
    comparison = tsv(rt_folder,'comparison_vs_confound');
    [found,order] = ismember(features,comparison.Model);
    assert(all(found),'Missing RT comparisons against confound baseline.');
    q = [1;comparison.q_BH_approximate(order)];
    limits = [min(-.34,min(rt.Q2_CI95_Low)-.03), max(.68,max(rt.Q2_CI95_High)+.03)];
    forest(out,"B_RT_Q2",[forest_width 3.13],rt.Q2,rt.Q2_CI95_Low,rt.Q2_CI95_High,["Confound baseline",pretty], ...
        [gray;blue;blue;gray;gray;orange;orange],q,0,limits,ceil(limits(1)/.3)*.3:.3:limits(2),'LOSO Q²',false,rt_vertical);
    pred = tsv(rt_folder,'predictions');

    scatter_models = ["PSD 0.083","PSD 0.125","GLM 0.125"];
    scatter_parts = ["B_RT_PSD_0p083","B_RT_PSD_0p125","B_RT_GLM_0p125"];
    scatter_colors = [blue;blue;orange];
    scatter_size = [72 94.19] * 2.54 / 72;
    rt_range = [150 320];
    for j = 1:numel(scatter_models)
        model = scatter_models(j);
        sub = pred(pred.Model==model,:);
        assert(height(sub)==rt.N(rt.Model==model));
        [f,ax] = canvas(scatter_size,[.27 .34 .70 .70*scatter_size(1)/scatter_size(2)]);
        plot(ax,rt_range,rt_range,'--','Color',[.63 .68 .73]);
        scatter(ax,sub.Observed_RT_ms,sub.Predicted_RT_ms,6,scatter_colors(j,:),'filled', ...
            'MarkerFaceAlpha',.75,'MarkerEdgeColor','w','LineWidth',.25);
        set(ax,'XLim',rt_range,'YLim',rt_range,'XTick',150:50:300,'YTick',150:50:300);
        ylabel(ax,'Predicted RT (ms)');
        xlabel(ax,'Observed RT (ms)');
        save_part(f,out,scatter_parts(j),scatter_size);
    end
end

if section == "main" || section == "identification"
    out = fullfile(stage,'Figure5','Main','UESTC_HZNU');
    forest_width = 214 * 2.54 / 72;
    identification_vertical = [.18795 .78521];
    map = interp1([0 1],[.94 .96 .98; .13 .31 .58],linspace(0,1,256));
    id = tsv(main,'C_identification_estimates');
    sig = tsv(main,'C_identification_signflip');
    forest(out,"C_HZNU_identification_accuracy",[forest_width 2.83],id.Accuracy,id.CI95_Low,id.CI95_High,["Task-band PSD","GLM"], ...
        [blue;orange],[1;sig.q_BH],id.Nominal_chance(1),[0 1],0:.25:.75,'Accuracy',true,identification_vertical);
    runs = tsv(main,'HZNU_identification_runpairs');
    identification_names = ["C_HZNU_PSD_runpairs","C_HZNU_GLM_runpairs"];
    for j = 1:2
        rr = runs(runs.Feature==id.Model(j),:);
        assert(height(rr)==30 && abs(mean(rr.Accuracy)-id.Accuracy(j))<1e-12);
        M = nan(6); M(sub2ind([6 6],rr.QueryRun,rr.ReferenceRun)) = rr.Accuracy;
        cm = [3.45 3.45];
        [f,ax] = canvas(cm,[.24 .24 .70 .70]);
        h = imagesc(ax,M,[0 1]); h.AlphaData = ~isnan(M);
        colormap(ax,map); ax.Color = [.91 .93 .95];
        format_grid(ax,string(1:6),string(1:6));
        ylabel(ax,'Query run');
        xlabel(ax,'Reference run');
        for row = 1:6
            text(ax,row,row,'–','HorizontalAlignment','center','Color',gray,'FontSize',S.annotation);
        end
        save_part(f,out,identification_names(j),cm);
    end
    [f,ax] = canvas([.80 2.63],[.07 .04892 .22 .84551]);
    imagesc(ax,1,[0 1],linspace(0,1,256)',[0 1]); colormap(ax,map);
    set(ax,'YDir','normal','YAxisLocation','right','YTick',[0 .5 1], ...
        'YTickLabel',{'0%','50%','100%'},'XTick',[],'Box','off','XLim',[.5 1.5],'YLim',[0 1]);
    save_part(f,out,"C_HZNU_identification_scale",[.80 2.63]);
end

if section == "supplement"
    out = fullfile(stage,'Figure5','Supplement','UESTC');
    counts = tsv(supp,'confusion_counts');
    band_stems = ["0p083","0p125","0p01_to_0p04","0p0625_to_0p25"];
    for k = 1:4
        stem = "Confusion_"+band_stems(k);
        confusion(out,stem,counts,bands(k),classes,band_labels(k));
    end
    contrasts = tsv(supp,'auc_pairwise_statistics');
    metrics = tsv(supp,'classification_metrics');
    AUCcolors = [S.colors(2,:); S.colors];
    AUCcolors = AUCcolors([1 3 2 4],:);
    for k = 1:3
        [f,ax] = canvas([4.98 4.18],[.20 .29 .76 .61]);
        rows = select(metrics(metrics.Dataset=="UESTC PSD",:),'Feature',bands,'Condition',classes(k));
        for i = 1:4
            bar(ax,i,rows.Estimate(i),.68,'FaceColor',AUCcolors(i,:),'EdgeColor',S.ink,'LineWidth',.55);
            errorbar(ax,i,rows.Estimate(i),rows.Estimate(i)-rows.CI_low(i),rows.CI_high(i)-rows.Estimate(i), ...
                'Color',S.ink,'LineStyle','none','CapSize',3,'LineWidth',.55);
        end
        z = contrasts(contrasts.Dataset=="UESTC PSD" & contrasts.Condition==classes(k) & contrasts.q<.05,:);
        [~,order] = sort(abs(z.DeltaAUC));
        for j = 1:height(z)
            t = z(order(j),:);
            a = find(bands==t.Feature1); b = find(bands==t.Feature2);
            y = 1.05+.082*(j-1);
            plot(ax,[a a b b],[y-.014 y y y-.014],'Color',S.ink,'LineWidth',.45);
            text(ax,mean([a b]),y+.009,stars(t.q),'HorizontalAlignment','center','FontSize',S.annotation);
        end
        set(ax,'XLim',[.5 4.5],'XTick',1:4,'XTickLabel',band_labels,'XTickLabelRotation',38, ...
            'YLim',[0 max(1.29,1.10+.082*height(z))],'YTick',[0 .5 1]);
        ylabel(ax,'AUC'); title(ax,classes(k)+" vs. others",'FontWeight','normal');
        save_part(f,out,"AUC_"+classes(k),[4.98 4.18]);
    end

    if isfile(fullfile(main,'Supplement_RT_alpha_estimates.tsv'))
        alpha = tsv(main,'Supplement_RT_alpha_estimates');
        alpha_names = ["RT_alpha_PSD","RT_alpha_GLM"];
        for kind = 1:2
            [f,ax] = canvas([7.71 4.66],[.17 .19 .79 .72]);
            if kind==1
                use = 1:3; label = 'PSD features'; color = AUCcolors(1:3,:);
                color(1,:) = [.39 .51 .89];
                marks = {'o','s','d'};
            else
                use = 5:6; label = 'GLM beta features'; color = [.96 .47 .38;S.colors(3,:)];
                marks = {'o','s'};
            end
            handles = gobjects(numel(use),1);
            for c = 1:numel(use)
                sub = sortrows(alpha(alpha.Feature==features(use(c)),:),'Alpha');
                fill(ax,[sub.Alpha;flipud(sub.Alpha)],[sub.CI95_Low;flipud(sub.CI95_High)], ...
                    color(c,:),'LineStyle','none','FaceAlpha',.12,'HandleVisibility','off');
                handles(c) = plot(ax,sub.Alpha,sub.Q2,'-','Color',color(c,:),'Marker',marks{c}, ...
                    'MarkerFaceColor',color(c,:),'MarkerSize',2.3,'LineWidth',.75);
            end
            lg = legend(ax,handles,erase(erase(pretty(use),'PSD '),'GLM '),'Location','north','NumColumns',2,'Box','off');
            lg.ItemTokenSize = [11 6];
            yline(ax,0,':','Color',gray,'HandleVisibility','off');
            set(ax,'XLim',[0 1.03],'XTick',0:.2:1,'YLim',[-.75 1],'YTick',-.75:.25:1);
            xlabel(ax,'Elastic net α'); ylabel(ax,'Predictive Q²'); title(ax,label,'FontWeight','normal');
            save_part(f,out,alpha_names(kind),[7.71 4.66]);
        end
    end

    out = fullfile(stage,'Figure5','Supplement','Replication');
    pred = tsv(supp,'replication_predictions');
    rep = unique(pred.Feature,'stable');
    roc = tsv(supp,'replication_roc');
    rep_stems = ["HZNU_0p0172","ZJU_0p05","ZJU_0p01_to_0p04"];
    names = ["~0.0172 Hz","0.05 Hz","0.01–0.04 Hz"];
    for k = 1:3
        [f,ax] = canvas([3.20 3.22],[.22 .23 .73 .65]);
        pair = ["Rest","Task"];
        h = gobjects(2,1);
        for c = 1:2
            rows = roc(roc.Feature==rep(k) & roc.Condition==pair(c),:);
            h(c) = plot(ax,rows.FalsePositiveRate,rows.TruePositiveRate,'Color',S.colors(c,:),'LineWidth',1.05);
        end
        plot(ax,[0 1],[0 1],'--','Color',[.61 .64 .67],'LineWidth',.55);
        set(ax,'XLim',[0 1],'YLim',[0 1],'XTick',0:.2:1,'YTick',0:.2:1);
        xlabel(ax,'False positive rate'); ylabel(ax,'True positive rate');
        title(ax,names(k),'FontWeight','normal');
        legend(ax,h,pair,'Location','southeast','Box','off');
        save_part(f,out,rep_stems(k)+"_ROC",[3.20 3.22]);
        confusion(out,rep_stems(k)+"_confusion",counts,rep(k),pair,"");
    end
end
end

function R = tsv(path,stem)
R = readtable(fullfile(path,[stem '.tsv']),'FileType','text','Delimiter','\t','TextType','string');
end

function R = select(T,field,terms,group,value)
R = T([],:);
for term = terms
    row = T(T.(field)==term & T.(group)==value,:);
    assert(height(row)==1,'Missing or duplicated Figure 5 estimate for %s.',term);
    R = [R;row]; %#ok<AGROW>
end
end

function [f,ax] = canvas(cm,pos)
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 cm]);
ax = axes(f,'Position',pos,'FontName','Arial','FontSize',6.5,'Box','off','TickDir','out','LineWidth',.55,'TickLength',[.015 .015]);
hold(ax,'on');
end

function forest(out,id,cm,v,low,high,label,col,q,ref,xr,xt,xlabel_text,pct,vertical)
S = panel_style();
[f,ax] = canvas(cm,[.30 vertical(1) .53 vertical(2)]);
xline(ax,ref,':','Color',[.57 .63 .69]);
n = numel(v);
for i = 1:n
    plot(ax,[low(i),high(i)],[i,i],'-','Color',col(i,:),'LineWidth',1);
    plot(ax,v(i),i,'o','Color',col(i,:),'MarkerFaceColor',col(i,:),'MarkerSize',3);
    if pct, value = sprintf('%.1f%%',v(i)*100); else, value = sprintf('%.3f',v(i)); end
    text(ax,xr(2)+.03*diff(xr),i,replace(string(value),'-','−')+" "+stars(q(i)), ...
        'FontSize',S.annotation,'FontWeight','bold','Color',col(i,:),'Clipping','off');
end
set(ax,'XLim',xr,'XTick',xt,'YLim',[.5 n+.5],'YDir','reverse','YTick',1:n,'YTickLabel',label);
if pct, ax.XTickLabel = compose('%g%%',100*xt); end
xlabel(ax,xlabel_text);
save_part(f,out,id,cm);
end

function format_grid(ax,rows,cols)
set(ax,'XLim',[.5 numel(cols)+.5],'YLim',[.5 numel(rows)+.5],'YDir','reverse', ...
    'XTick',1:numel(cols),'XTickLabel',cols,'YTick',1:numel(rows),'YTickLabel',rows, ...
    'XTickLabelRotation',0,'TickLength',[0 0]);
end

function confusion(out,stem,T,feature,classes,title_text)
S = panel_style();
n = numel(classes);
raw = zeros(n);
for i = 1:n
    for j = 1:n
        v = T.Count(T.Feature==feature & T.TrueCondition==classes(i) & T.PredictedCondition==classes(j));
        assert(numel(v)<=1); if ~isempty(v), raw(i,j) = v; end
    end
end
share = raw./sum(raw,2);
assert(all(isfinite(share),'all'));
for rates = 0:1
    if rates
        values = [diag(share),1-diag(share)];
        good = repmat([true false],n,1);
        columns = ["Correct","Error"];
        cm = [2.75 2.54]; pos = [.30 .21 .65 .73]; id = stem+"_rates";
    else
        values = share; good = logical(eye(n)); columns = classes;
        cm = [2.58 2.54]; pos = [.35 .26 .62 .61]; id = stem+"_counts";
        if n==2, cm = [2.97 2.74]; pos = [.24 .18 .73 .78]; end
    end
    [f,ax] = canvas(cm,pos);
    rgb = ones(size(values,1),size(values,2),3);
    for i = 1:size(values,1)
        for j = 1:size(values,2)
            hue = [.05 .43 .67]; if ~good(i,j), hue = [.87 .37 .19]; end
            rgb(i,j,:) = 1-min(1,1.2*values(i,j))*(1-hue);
        end
    end
    image(ax,rgb); format_grid(ax,classes,columns);
    if ~rates && n==3, xtickangle(ax,35); end
    if ~rates && strlength(title_text)>0, title(ax,title_text,'FontWeight','normal'); end
    for i = 1:size(values,1)
        for j = 1:size(values,2)
            ink = S.ink;
            if mean(rgb(i,j,:))<.55, ink = [1 1 1]; end
            if rates, value = sprintf('%.1f%%',100*values(i,j)); else, value = sprintf('%d',raw(i,j)); end
            text(ax,j,i,value,'HorizontalAlignment','center','Color',ink, ...
                'FontSize',S.annotation-.5*rates);
        end
    end
    save_part(f,out,id,cm);
end
end

function a = stars(q)
a = repmat('*',1,nnz(q<[.05 .01 .001]));
end

function save_part(f,out,name,cm)
export_panel(f,fullfile(out,name+".png"),cm);
close(f);
end

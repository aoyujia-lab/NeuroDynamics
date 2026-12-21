function draw_figure7(Q,S,panel_root,section)
% Render the reference curves, gain sweeps, and connectivity controls.
region_names = ["input_regions","other_regions"];
band_names = ["low","0p083","0p125"];

if ismember(section,["main","all"])
    main = fullfile(panel_root,'Main');
    draw_reference(Q,Q.spectra,fullfile(main,'Reference_PSD'),region_names,false);
    draw_amplitudes(Q,fullfile(main,'Input_amplitude'),region_names,band_names);
    draw_joint(Q,fullfile(main,'Steady'),region_names,band_names,1);
end
if ismember(section,["supplement","all"])
    supplement = fullfile(panel_root,'Supplement');
    draw_joint(Q,fullfile(supplement,'Unsteady'),region_names,band_names,2);
    if ~isempty(fieldnames(Q.coherence))
        draw_reference(Q,Q.coherence,fullfile(supplement,'Reference_coherence'),region_names,true);
    end
    controls = fullfile(supplement,'SC_controls');
    draw_controls(S,S.stats,fullfile(controls,'Power'),region_names,band_names(2:3), ...
        1e6,'Task − Rest (10^{-6} BOLD^{2})');
    if isfield(S,'coherence')
        draw_controls(S,S.coherence,fullfile(controls,'Coherence'),region_names,band_names(2:3), ...
            1,'Task − Rest coherence');
    end
end
end

function draw_reference(Q,S,out,regions,is_coherence)
style = panel_style();
conditions = {'Rest','Steady','Unsteady'};
lines = {':','-','--'};
f = Q.frequency(:);
for region = 1:2
    [fig,ax,cm] = canvas();
    h = gobjects(3,1);
    for k = 1:3
        low = S.low(:,k,region);
        if ~is_coherence, low = max(low,realmin); end
        h(k) = draw_interval(ax,f,S.mean(:,k,region),low,S.high(:,k,region), ...
            style.colors(k,:),lines{k});
    end
    xline(ax,1/12,':','HandleVisibility','off');
    xline(ax,1/8,':','HandleVisibility','off');
    set(ax,'XScale','log','XLim',[f(1) .25],'XTick',[.01 .02 .04 1/12 1/8 .25], ...
        'XTickLabel',{'0.01','0.02','0.04','0.083','0.125','0.25'});
    if is_coherence
        ylim(ax,[0 1]);
        ylabel(ax,'Welch coherence');
    else
        set(ax,'YScale','log');
        ylabel(ax,'PSD (BOLD^{2}/Hz)');
    end
    xlabel(ax,'Frequency (Hz)');
    title(ax,Q.regions(region),'FontWeight','normal');
    legend(ax,h,conditions,'Location','best','Box','off');
    save_plot(fig,out,regions(region),cm);
end
end

function draw_amplitudes(Q,out,regions,bands)
[~,row] = min(abs(Q.plan.gain_values{1}-Q.reference(1)));
jobs = squeeze(Q.plan.joint{1}(row,:,:));
x = Q.plan.input_levels(:);
style = panel_style();
for region = 1:2
    for band = 1:3
        [fig,ax,cm] = canvas();
        h = gobjects(2,1);
        for task = 1:2
            id = jobs(:,task);
            h(task) = draw_interval(ax,x,1e6*Q.delta.mean(id,band,region), ...
                1e6*Q.delta.low(id,band,region),1e6*Q.delta.high(id,band,region), ...
                style.colors(task+1,:),'-');
        end
        yline(ax,0,':','HandleVisibility','off');
        xline(ax,Q.amplitude,':','HandleVisibility','off');
        xlim(ax,[0 .5]); xticks(ax,[0 .25 .5]);
        xlabel(ax,'Input amplitude');
        ylabel(ax,'Task − Rest (10^{-6} BOLD^{2})');
        title(ax,Q.regions(region)+" | "+Q.bands(band),'FontWeight','normal');
        legend(ax,h,Q.plan.condition_names,'Location','best','Box','off');
        save_plot(fig,out,regions(region)+"_"+bands(band),cm);
    end
end
end

function draw_joint(Q,out,regions,bands,task)
cmap = interp1([0 .5 1],[.13 .32 .62;1 1 1;.68 .18 .13],linspace(0,1,257));
gain_stems = ["alpha","beta","r0"];
for region = 1:2
    for band = 1:3
        % The same scale is used for both task protocols and every gain.
        limit = 1e6*max(abs(cellfun(@(ids) max(abs(Q.delta.mean(ids(:),band,region)), ...
            [],'omitnan'),Q.plan.joint)));
        if ~isfinite(limit) || limit==0, limit=1; end
        threshold = .13*limit;
        color_limit = symmetric_log(limit,threshold);
        for gain = 1:3
            grid = Q.plan.joint{gain}(:,:,task);
            x_edges = cell_edges(Q.plan.input_levels);
            y_edges = cell_edges(Q.plan.gain_values{gain});
            [X,Y] = meshgrid(x_edges,y_edges);
            values = reshape(Q.delta.mean(grid(:),band,region),size(grid))*1e6;
            padded = nan(size(values)+1);
            padded(1:size(values,1),1:size(values,2)) = symmetric_log(values,threshold);
            [fig,ax,cm] = canvas();
            ax.Position = [.15 .19 .61 .70];
            surface(ax,X,Y,zeros(size(padded)),padded,'EdgeColor','none','FaceColor','flat');
            view(ax,2);
            xlim(ax,[x_edges(1) x_edges(end)]); ylim(ax,[y_edges(1) y_edges(end)]);
            clim(ax,[-color_limit color_limit]); colormap(ax,cmap);
            key = colorbar(ax);
            key.Ticks = [-color_limit 0 color_limit];
            key.TickLabels = compose('%.2g',[-limit 0 limit]);
            key.Label.String = 'Task − Rest (10^{-6} BOLD^{2})';
            plot3(ax,Q.amplitude,Q.reference(gain),1,'k+','MarkerSize',5);
            xticks(ax,[0 .25 .5]);
            xlabel(ax,'Input amplitude'); ylabel(ax,Q.plan.gain_names{gain});
            title(ax,Q.regions(region)+" | "+Q.bands(band),'FontWeight','normal');
            save_plot(fig,out,regions(region)+"_"+gain_stems(gain)+"_"+bands(band),cm);
        end
    end
end
end

function out = symmetric_log(values,threshold)
% Match the linear center and logarithmic tails used in the reference sweep.
scaled = abs(values)/threshold;
linear_slope = .70/(1-1/10);
out = sign(values).*(linear_slope*min(scaled,1)+log10(max(scaled,1)));
end

function draw_controls(S,metrics,out,regions,bands,scale,label)
style = panel_style();
for region = 1:2
    for band = 1:2
        [fig,ax,cm] = canvas();
        h = gobjects(2,1);
        for task = 1:2
            ids = find(S.jobs.Protocol==task+1);
            [choice,order] = sort(S.jobs.SC(ids));
            ids = ids(order);
            value = metrics.mean(ids,band,region)*scale;
            lo = metrics.low(ids,band,region)*scale;
            hi = metrics.high(ids,band,region)*scale;
            color = style.colors(task+1,:);
            h(task) = errorbar(ax,choice+(task-1.5)*.15,value,value-lo,hi-value,'o', ...
                'Color',color,'MarkerFaceColor',color);
        end
        yline(ax,0,':','HandleVisibility','off');
        xlim(ax,[.5 3.5]); xticks(ax,1:3); xticklabels(ax,S.controls);
        ylabel(ax,label);
        title(ax,S.regions(region)+" | "+S.bands(band),'FontWeight','normal');
        legend(ax,h,{'Steady','Unsteady'},'Box','off','Location','best');
        save_plot(fig,out,regions(region)+"_"+bands(band),cm);
    end
end
end

function h = draw_interval(ax,x,mean_value,low,high,color,line_style)
fill(ax,[x;flipud(x)],[low;flipud(high)],color, ...
    'FaceAlpha',.13,'EdgeColor','none','HandleVisibility','off');
h = plot(ax,x,mean_value,'Color',color,'LineStyle',line_style,'LineWidth',1.2);
end

function [fig,ax,cm] = canvas()
cm = [8.5 5.5];
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 cm]);
ax = axes(fig,'Position',[.17 .21 .76 .69], ...
    'FontName','Arial','FontSize',7,'Box','off','TickDir','out');
hold(ax,'on');
end

function save_plot(fig,out,name,cm)
export_panel(fig,fullfile(out,name+".png"),cm);
close(fig);
end

function edges = cell_edges(centers)
% Compute cell boundaries for possibly unevenly spaced gains.
centers = centers(:)';
mid = (centers(1:end-1)+centers(2:end))/2;
edges = [2*centers(1)-mid(1),mid,2*centers(end)-mid(end)];
end

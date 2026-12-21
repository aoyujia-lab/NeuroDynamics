function draw_figure6(R,stage,section)
x = R.level;
frequency = R.frequency;
S = panel_style();
figure_cm = [6.4 4.3];
band_names = ["low","0p083","0p125"];

if section == "main"
    out = fullfile(stage,'Figure6','Main');
else
    out = fullfile(stage,'Figure6','Supplement');
end
[fig,ax] = canvas(figure_cm,[.20 .28 .74 .66]);
h = gobjects(3,1);
for k = 1:3
    Q = R.spectrum;
    h(k) = interval(ax,frequency,Q.mean(k,:),Q.low(k,:),Q.high(k,:),S.colors(k,:),k,true);
end
for peak = [1/12 1/8], xline(ax,peak,':','Color',[.67 .71 .76]); end
ticks = [.01 .04 1/12 1/8 .25];
set(ax,'XScale','log','YScale','log','XLim',[.01 .25], ...
    'XTick',ticks,'XTickLabel',[],'XTickLabelRotation',0, ...
    'YLim',[4e-7 3e-4],'YTick',[1e-6 1e-5 1e-4]);
positions = log(ticks/.01)/log(.25/.01) + [0 0 -.025 .025 0];
labels = {'0.01','0.04','0.083','0.125','0.25'};
for j = 1:numel(ticks)
    text(ax,positions(j),-.055,labels{j},'Units','normalized', ...
        'FontSize',S.tick,'HorizontalAlignment','center','VerticalAlignment','top','Clipping','off');
end
lab = xlabel(ax,'Frequency (Hz)'); lab.Units = 'normalized'; lab.Position = [.5 -.212 0];
ylabel(ax,'PSD (BOLD^{2}/Hz)');
legend(ax,h,{'Rest','Steady','Unsteady'},'Location','best','Box','off');
save_part(fig,out,"reference_spectra",figure_cm);

if section == "main"

    for b = 1:3
        [fig,ax] = canvas(figure_cm,[.23 .28 .74 .66]);
        for k = 2:3
            Q = R.power(k);
            h(k) = interval(ax,x,Q.mean(:,b)*1e6,Q.low(:,b)*1e6,Q.high(:,b)*1e6,S.colors(k,:),k,false);
        end
        xline(ax,R.reference_amplitude,':','Color',[.67 .71 .76]);
        set(ax,'XLim',[-.01 .51],'XTick',0:.1:.5);
        xlabel(ax,'Input amplitude');
        ylabel(ax,'Task − Rest (10^{-6} BOLD^{2})');
        yl = [-.004 .117;-.027 .812;-.04 1.66];
        yt = {0:.04:.08,0:.25:.75,0:.5:1.5};
        set(ax,'YLim',yl(b,:),'YTick',yt{b});
        title(ax,R.band_names(b),'FontWeight','normal');
        legend(ax,h(2:3),{'Steady','Unsteady'},'Location','best','Box','off');
        save_part(fig,out,"B_input_amplitude_"+band_names(b),figure_cm);
    end
    draw_gain_sweeps(R,S,out,band_names,2:3,1);
else
    draw_gain_sweeps(R,S,out,band_names,1:3,1:size(R.joint,3));
end
end

function draw_gain_sweeps(R,S,out,band_names,bands,tasks)
% Show all local parameter sweeps as independent heatmaps.
levels = linspace(-20,20,13);
condition = ["Steady","Unsteady"];
parameter_labels = ["a","b","A","B","C1","C2","C3","C4"];
palette = interp1([-1 0 1],[.13 .37 .62; .98 .98 .98; .70 .21 .15],linspace(-1,1,257));
cm = [6.8 4.8];
for band = bands
    limit = 1e6*max(abs([R.joint(:,band,:).mean]),[],'all');
    if limit==0, limit=1; end
    for task = tasks
        destination = fullfile(out,condition(task));
        for parameter = 1:numel(parameter_labels)
            [fig,ax] = canvas(cm,[.19 .20 .58 .69]);
            imagesc(ax,R.level,levels,R.joint(parameter,band,task).mean*1e6);
            colormap(ax,palette);
            clim(ax,[-limit limit]);
            set(ax,'YDir','normal','XTick',[0 .25 .5],'YTick',[-20 0 20],'Box','on');
            xlabel(ax,'Input amplitude');
            ylabel(ax,'Parameter change (%)');
            title(ax,condition(task)+" | "+parameter_labels(parameter)+" | "+R.band_names(band), ...
                'FontWeight','normal');
            key = colorbar(ax);
            key.FontName = S.font;
            key.Label.String = 'Task − Rest (10^{-6} BOLD^{2})';
            name = "gain_"+R.parameter_names(parameter)+"_"+band_names(band);
            save_part(fig,destination,name,cm);
        end
    end
end
end

function [fig,ax] = canvas(cm,pos)
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 cm]);
ax = axes(fig,'Position',pos,'FontName','Arial','FontSize',6.5,'Box','off','TickDir','out','LineWidth',.55);
hold(ax,'on');
end

function h = interval(ax,x,m,lo,hi,color,condition,log_scale)
x = x(:); m = m(:); lo = lo(:); hi = hi(:);
if log_scale, lo = max(lo,1e-15); end
fill(ax,[x;flipud(x)],[lo;flipud(hi)],color,'FaceAlpha',.12,'EdgeColor','none','HandleVisibility','off');
styles = {':','-','--'};
if log_scale, marker = 'none'; else, marker = 'o'; end
h = plot(ax,x,m,'LineStyle',styles{condition},'Color',color, ...
    'LineWidth',.95,'Marker',marker,'MarkerSize',2.6,'MarkerFaceColor',color);
end

function save_part(fig,out,name,cm)
export_panel(fig,fullfile(out,name+".png"),cm);
close(fig);
end

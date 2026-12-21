function draw_figure2_mean_fd(freq,power,band_power,conditions,C,stats,band_names,band_stems,pairs,panels)
if ~isfolder(panels), mkdir(panels); end

V.font='Arial';
V.font_pt=6.5;
V.tick_pt=6;
V.axes_width=.55;
V.axes_color=[.20 .20 .20];
V.colors=[.42 .46 .50; .18 .36 .80; .88 .29 .20];
V.line_width=1.1;
V.frequency_ticks=[.01 .02 .04 1/12 1/8 .25];
V.frequency_labels={'0.01','0.02','0.04','0.083','0.125','0.25'};
V.resolution=600;
V.spectrum_cm=[9.40 4.85];
V.single_cm=[3.65 3.68];
V.ci_alpha=.12;
V.paired_color=[.85 .85 .85];
V.paired_width=.30;
opengl software;
draw_spectrum(freq,power,conditions,C,panels,V);

for b=1:numel(band_names)
    q=stats.q((b-1)*size(pairs,1)+(1:size(pairs,1)));
    single=make_figure(V.single_cm);
    ax=make_axes(single,[.24 .25 .72 .63],V);
    draw_band(ax,band_power(:,:,b),conditions,band_names{b},pairs,q,V);
    save_png(single,fullfile(panels,['FD_band_' band_stems{b}]),V.single_cm,V);
end


end

%% Plotting helpers
function draw_spectrum(freq,power,conditions,C,out,V)
[mu,lower,upper]=bootstrap_spectrum(power);
fig=make_figure(V.spectrum_cm);
ax=make_axes(fig,[.145 .185 .82 .77],V);
set(ax,'YScale','log');
curves=gobjects(1,numel(conditions));
for c=1:numel(conditions)
    fill(ax,[freq;flipud(freq)],[lower(:,c);flipud(upper(:,c))], ...
        V.colors(c,:),'FaceAlpha',V.ci_alpha,'EdgeColor','none','HandleVisibility','off');
end
for c=1:numel(conditions)
    curves(c)=plot(ax,freq,mu(:,c),'Color',V.colors(c,:),'LineWidth',V.line_width);
end
for peak=[1/12 1/8]
    xline(ax,peak,':','Color',[.65 .65 .65],'LineWidth',.55,'HandleVisibility','off');
end
set(ax,'XScale','log','XLim',C.psd.freq_range,'XTick',V.frequency_ticks, ...
    'XTickLabel',V.frequency_labels,'XTickLabelRotation',0);
limits=log([min(lower,[],'all') max(upper,[],'all')]);
ylim(ax,exp(limits+[-.05 .05]*diff(limits)));
xlabel(ax,'Frequency (Hz)'); ylabel(ax,'FD PSD (mm^{2}/Hz)');
legend(ax,curves,conditions,'Location','northeast','Box','off','FontSize',V.tick_pt);
save_png(fig,fullfile(out,'FD_mean_PSD'),V.spectrum_cm,V);
end

function draw_band(ax,values,conditions,band,pairs,q,V)
n=size(values,1);
offset=.14*((mod((1:n)'*17,n)/(n-1))-.5);
x=offset+(1:3);
plot(ax,x',values','Color',V.paired_color,'LineWidth',V.paired_width);
for c=1:numel(conditions)
    scatter(ax,x(:,c),values(:,c),8,V.colors(c,:),'filled', ...
        'MarkerFaceAlpha',.65,'MarkerEdgeColor','none');
end
[mu,lo,hi]=bootstrap_mean(values');
mu=mu'; lo=lo'; hi=hi';
errorbar(ax,1:3,mu,mu-lo,hi-mu,'k.','LineStyle','none','CapSize',3,'MarkerSize',7,'LineWidth',.7);
top=max([values(:);hi']);
for p=1:size(pairs,1)
    ends=pairs(p,:);
    y=top*(1.075+.12*(p-1));
    plot(ax,ends([1 1 2 2]),y+top*[-.028 0 0 -.028],'Color',[.35 .35 .35],'LineWidth',.45);
    label='ns';
    if q(p)<.05, label=repmat('*',1,sum(q(p)<[.05 .01 .001])); end
    text(ax,mean(ends),y+.014*top,label,'FontName',V.font,'FontSize',5.6, ...
        'HorizontalAlignment','center','VerticalAlignment','bottom');
end
set(ax,'XLim',[.55 3.45],'YLim',[0 1.46*top],'XTick',1:3,'XTickLabel',conditions, ...
    'XTickLabelRotation',45);
ylabel(ax,'FD PSD (mm^2/Hz)');
title(ax,band,'FontWeight','normal','FontSize',V.font_pt);
end

function fig=make_figure(size_cm)
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 size_cm]);
end

function ax=make_axes(fig,position,V)
ax=axes(fig,'Position',position,'FontName',V.font,'FontSize',V.tick_pt, ...
    'LineWidth',V.axes_width,'Box','off','TickDir','out','TickLength',[.025 .025], ...
    'XColor',V.axes_color,'YColor',V.axes_color);
ax.XLabel.FontSize=V.font_pt;
ax.YLabel.FontSize=V.font_pt;
hold(ax,'on');
end

function save_png(fig,stem,size_cm,~)
export_panel(fig,[stem '.png'],size_cm);
close(fig);
end

function draw_additive_control(R,band_stats,panels,PLE)

% Figure 2 styles, with the compact Figure 4 canvas sizes.
V.font = 'Arial';
V.font_pt = 6.5;
V.tick_pt = 6;
V.figure_color = [1 1 1];
V.axes_color = [.20 .20 .20];
V.axes_width = .55;
V.tick_length = [.025 .025];
V.colors = [.42 .46 .50; .18 .36 .80; .88 .29 .20];
V.line_style = '-';
V.line_width = 1.1;
V.curve_order = [1 3 2];
V.ci_level = .95;
V.shade_alpha = .12;
V.guide_color = [.70 .70 .70];
V.guide_width = .45;
V.guide_style = ':';
V.zero_style = '--';
V.frequency_scale = 'log';
V.frequency_limits = R.config.psd.freq_range;
V.frequency_ticks = [.01 .02 .04 1/12 1/8 .25];
V.frequency_labels = {'0.01','0.02','0.04','0.083','0.125','0.25'};
V.frequency_tick_angle = 0;
V.task_frequencies = [1/12 1/8];

V.spectrum_size_cm = [6.00 4.25];
V.spectrum_margins_cm = [1.10 .83 .30 .20];
V.stat_size_cm = [4.45 3.45];
V.stat_axes = [.96 .68 3.33 2.56]./[V.stat_size_cm V.stat_size_cm];
V.condition_angle = 0;
V.point_size = 1.75;
V.point_alpha = .65;
V.point_marker = 'o';
V.paired_color = [.82 .82 .82];
V.paired_width = .30;
V.paired_alpha = .48;
V.jitter = .085;
V.summary_color = [0 0 0];
V.summary_width = 1.0;
V.summary_size = 2.1;
V.summary_cap = .65;
V.stat_bottom_padding = .08;
V.stat_top_padding = .86;
V.bracket_color = [.35 .35 .35];
V.bracket_width = .45;
V.bracket_offset = .09;
V.bracket_step = .24;
V.bracket_height = .024;
V.star_offset = .018;
V.ns_offset = .018;
V.star_pt = 6;
V.ns_pt = 5;
V.q_thresholds = [.05 .01 .001];

% Frequency diagnostic styling follows the Figure 2 supplement.
V.frequency_size_cm = [8.65 5.45];
V.frequency_margins_cm = [1.20 .87 .25 .22];
V.diagnostic_colors = [.12 .12 .12; V.colors(2,:)];
V.diagnostic_width = .9;
V.null_alpha = .18;
V.cluster_line_width = 1.7;
V.cluster_offsets = [.05 .105];
V.diagnostic_padding = [.15 .04];
V.correlation_limits = [-1 1.04];
V.resolution = 600;

opengl software;
draw_supplement(R,band_stats,panels,V);
draw_supplement(R,PLE.stats,panels,V,PLE);

end

function draw_supplement(R,stats,panels,V,PLE)
if ~isfolder(panels), mkdir(panels); end
sources={'empirical','additive'};
band_stems={'0p083','0p125','low','broad'};
pairs=[1 2; 2 3; 1 3];
has_ple=nargin==5;
if has_ple
    spectra={PLE.empirical.fitted,PLE.additive.fitted; PLE.empirical.deviation,PLE.additive.deviation};
    spectrum_stems={'fitted_ple','frequency_deviation'};
    spectrum_labels={'Fitted PSD ((%BOLD)^{2}/Hz)','PSD deviation ((%BOLD)^{2}/Hz)'};
    values={PLE.empirical.values,PLE.additive.values};
    metric_names=PLE.metric_names;
    metric_stems=PLE.stems;
    for source=1:2, values{source}(:,:,3:end)=1000*values{source}(:,:,3:end); end
    metric_labels=[{'PSD ((%BOLD)^{2}/Hz)','Exponent'},repmat({'10^{-3} (%BOLD)^{2}'},1,4)];
else
    stats.Target=stats.Band;
    stats.Estimate=stats.MeanLinearChange;
    spectra={R.empirical.power,R.additive.power};
    spectrum_stems={'spectrum'};
    spectrum_labels={'PSD ((%BOLD)^{2}/Hz)'};
    values={1000*R.empirical.band,1000*R.additive.band};
    metric_names=R.band_names;
    metric_labels=repmat({'10^{-3} (%BOLD)^{2}'},1,4);
end

for mode=1:size(spectra,1)
    spectrum_limits=[Inf -Inf];
    for source=1:2
        Y=spectra{mode,source};
        [~,bottom,top]=bootstrap_spectrum(Y);
        spectrum_limits=[min(spectrum_limits(1),min(bottom(:))),max(spectrum_limits(2),max(top(:)))];
    end
    if mode==1, spectrum_limits=log(spectrum_limits); end
    spectrum_limits=spectrum_limits+[-1 1]*.04*diff(spectrum_limits);
    if mode==1, spectrum_limits=exp(spectrum_limits); end
    for source=1:2
        stem=[spectrum_stems{mode} '_' sources{source}];
        draw_spectrum(spectra{mode,source},R.freq,spectrum_labels{mode}, ...
            spectrum_limits,mode==2,fullfile(panels,stem),V);
    end
end

for source=1:2
    name=sources{source};
    for metric=1:numel(metric_names)
        y=values{source}(:,:,metric);
        across_sources=[values{1}(:,:,metric); values{2}(:,:,metric)];
        q=zeros(size(pairs,1),1);
        for k=1:size(pairs,1)
            left=pairs(k,1); right=pairs(k,2);
            row=strcmp(stats.Source,name) & strcmp(stats.Reference,R.conditions{left}) ...
                & strcmp(stats.Condition,R.conditions{right}) & strcmp(stats.Target,metric_names{metric});
            q(k)=stats.q_joint(row);
        end
        if has_ple
            stem=[metric_stems{metric} '_' name];
        else
            stem=['band_' name '_' band_stems{metric}];
        end
        draw_statistic(y,across_sources,q,pairs,R.conditions,metric_labels{metric},fullfile(panels,stem),V);
    end
end
if has_ple, return; end

for k=1:4
    fig=new_figure(V.frequency_size_cm,V);
    ax=axes(fig); hold(ax,'on');
    style_axes(ax,axis_position(V.frequency_size_cm,V.frequency_margins_cm),V);
    if k<=2
        simulated=squeeze(R.null.t(:,k,:));
        empirical=R.empirical.t(:,k); added=R.additive.t(:,k);
        stem=['frequency_' lower(R.conditions{k+1}) '_minus_rest'];
        label='Paired t (PSD)';
    else
        anchor=k-2;
        simulated=squeeze(R.null.correlation(:,anchor,:));
        empirical=R.empirical.correlation(:,anchor); added=R.additive.correlation(:,anchor);
        stem=['peak_correlation_' band_stems{anchor}];
        label='Across-subject Pearson r';
    end
    bounds=prctile(simulated,[2.5 97.5],2);
    shade(ax,R.freq,bounds(:,1),bounds(:,2),V.diagnostic_colors(2,:),V.null_alpha);
    plot(ax,R.freq,added,'Color',V.diagnostic_colors(2,:),'LineWidth',V.diagnostic_width);
    plot(ax,R.freq,empirical,'Color',V.diagnostic_colors(1,:),'LineWidth',V.diagnostic_width);
    yline(ax,0,V.guide_style,'Color',V.guide_color,'LineWidth',V.guide_width);
    frequency_axes(ax,V); ylabel(ax,label);
    if k<=2
        limits=ylim(ax); span=diff(limits);
        ylim(ax,limits+[-1 1].*V.diagnostic_padding*span);

        for source=1:2
            line=(limits(1)-V.cluster_offsets(source)*span)*ones(size(R.freq));
            line(~R.cluster{source,k}.sig_joint)=NaN;
            plot(ax,R.freq,line,'Color',V.diagnostic_colors(source,:),'LineWidth',V.cluster_line_width);
        end
    else
        ylim(ax,V.correlation_limits);
    end
    save_panel(fig,fullfile(panels,stem),V.frequency_size_cm,V);
end
end

function position=axis_position(size_cm,margins)
position=[margins(1:2) size_cm-margins(1:2)-margins(3:4)]./[size_cm size_cm];
end

function fig = new_figure(size_cm,V)
fig = figure('Visible','off','Color',V.figure_color,'Units','centimeters', ...
    'Position',[2 2 size_cm],'Renderer','opengl');
end

function style_axes(ax,position,V)
set(ax,'Position',position,'FontName',V.font,'FontSize',V.tick_pt, ...
    'LineWidth',V.axes_width,'Box','off','TickDir','out','TickLength',V.tick_length, ...
    'XColor',V.axes_color,'YColor',V.axes_color,'XGrid','off','YGrid','off');
ax.XLabel.FontSize=V.font_pt; ax.YLabel.FontSize=V.font_pt;
title(ax,'');
end

function draw_spectrum(y,f,label,limits,show_zero,stem,V)
size_cm=V.spectrum_size_cm; fig=new_figure(size_cm,V);
ax=axes(fig); hold(ax,'on');
if ~show_zero, set(ax,'YScale','log'); end
[mu,lo,hi]=bootstrap_spectrum(y);
for c=1:3
    fill(ax,[f;flipud(f)],[lo(:,c);flipud(hi(:,c))],V.colors(c,:), ...
        'FaceAlpha',V.shade_alpha,'EdgeColor','none','HandleVisibility','off');
end
for c=V.curve_order
    plot(ax,f,mu(:,c),'Color',V.colors(c,:),'LineWidth',V.line_width);
end
xlabel(ax,'Frequency (Hz)'); ylabel(ax,label);
style_axes(ax,axis_position(size_cm,V.spectrum_margins_cm),V);
frequency_axes(ax,V);
if show_zero, yline(ax,0,V.zero_style,'Color',V.guide_color,'LineWidth',V.guide_width); end
ylim(ax,limits);
save_panel(fig,stem,size_cm,V);
end

function draw_statistic(y,across_sources,q,pairs,conditions,ylabel_text,stem,V)
fig=new_figure(V.stat_size_cm,V);
ax = axes(fig);
draw_paired_values(ax,y,V);
style_axes(ax,V.stat_axes,V);
ylabel(ax,ylabel_text);
set(ax,'XLim',[.6 3.4],'XTick',1:3,'XTickLabel',conditions,'XTickLabelRotation',V.condition_angle);
peak=max(across_sources(:)); low=min(across_sources(:)); span=peak-low;
ylim(ax,[low-V.stat_bottom_padding*span peak+V.stat_top_padding*span]);
hold(ax,'on');
for k=1:size(pairs,1)
    xx=pairs(k,:);
    level=peak+(V.bracket_offset+V.bracket_step*(k-1))*span;
    plot(ax,[xx(1) xx(1) xx(2) xx(2)],level+[0 -V.bracket_height -V.bracket_height 0]*span, ...
        'Color',V.bracket_color,'LineWidth',V.bracket_width);
    label=significance_label(q(k),V);
    offset=V.star_offset; font_pt=V.star_pt;
    if strcmp(label,'ns'), offset=V.ns_offset; font_pt=V.ns_pt; end
    text(ax,mean(xx),level+offset*span,label,'HorizontalAlignment','center', ...
        'VerticalAlignment','bottom','FontName',V.font,'FontSize',font_pt);
end
save_panel(fig,stem,V.stat_size_cm,V);
end

function frequency_axes(ax,V)
set(ax,'XScale',V.frequency_scale,'XLim',V.frequency_limits,'XTick',V.frequency_ticks, ...
    'XTickLabel',V.frequency_labels,'XTickLabelRotation',V.frequency_tick_angle);
xlabel(ax,'Frequency (Hz)');
for peak=V.task_frequencies
    xline(ax,peak,V.guide_style,'Color',V.guide_color,'LineWidth',V.guide_width);
end
end

function shade(ax,x,low,high,color,alpha)
fill(ax,[x;flipud(x)],[low;flipud(high)],color,'FaceAlpha',alpha,'EdgeColor','none');
end

function label=significance_label(q,V)
if q<V.q_thresholds(3), label='***';
elseif q<V.q_thresholds(2), label='**';
elseif q<V.q_thresholds(1), label='*';
else, label='ns';
end
end

function save_panel(fig,stem,size_cm,~)
export_panel(fig,[stem '.png'],size_cm);
close(fig);
end

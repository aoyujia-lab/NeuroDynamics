function draw_figure2_replication(replication,panels)

V.font = 'Arial';
V.font_pt = 6.5;
V.tick_pt = 6;
V.legend_pt = 5.5;
V.colors = [.42 .46 .50; .18 .36 .80];
V.line_width = .9;
V.shade_alpha = .12;
V.paired_color = [.82 .82 .82];
V.paired_width = .3;
V.point_size = 5.5;
V.summary_size = 2.2;
V.summary_width = .7;
V.summary_cap = 3;
V.star_pt = 6;
V.ns_pt = 5;
V.pair_labels = {'Rest','Task'};
V.star_offset = -.07;
V.ns_offset = 0;
V.spectrum_ticks.HZNU = [.01 1/58 .05 .10 .25 .50];
V.spectrum_ticks.ZJU = [.01 .02 .05 .10 .25];
V.spectrum_cm = [5.1 3.80];
V.stat_cm.ZJU = [2.00 2.50];
V.stat_cm.HZNU = [2.00 2.50];
V.map_cm = [1.85 1.30];
% Physical margins: [left bottom right top], cm.
V.spectrum_margins_cm = [.84 .70 .25 .18];
V.stat_margins_cm = [.83 .41 .09 .18];
V.map_limit = 10;
V.map_anchors = [.02 .22 .60; .08 .45 .76; .96 .96 .96; .94 .36 .12; .65 .02 .08];
V.map_positions = [.005 .505 .49 .49; .505 .505 .49 .49; .005 .005 .49 .49; .505 .005 .49 .49];
V.map_angles = [-90 90 90 -90];
V.map_q = .05;
V.resolution = 600;
V.colorbar = interp1(linspace(0,1,5),V.map_anchors,linspace(0,1,256));

opengl software;
for i = 1:numel(replication)
    R = replication(i);
    folder = fullfile(panels,R.config.name);
    if ~exist(folder,'dir'), mkdir(folder); end
    draw_spectrum(R,folder,V);
    S = R.stats;
    [~,brain,roi] = replication_measures(S);
    values = {S.brain.subject.background_level,S.brain.subject.ple};
    stems = {'B_background','C_exponent'};
    ylabels = {'PSD ((%BOLD)^{2}/Hz)','Exponent'};
    for b = 1:numel(S.brain.band)
        values{end+1} = 1000*S.brain.subject.absolute(:,:,b);
        stems{end+1} = ['E_raw_' matlab.lang.makeValidName(S.brain.band(b).label)];
        ylabels{end+1} = '10^{-3} (%BOLD)^{2}';
    end
    for b = 1:numel(S.brain.band)
        values{end+1} = 1000*S.brain.subject.deviation(:,:,b);
        stems{end+1} = R.config.deviation_filenames{b};
        ylabels{end+1} = '10^{-3} (%BOLD)^{2}';
    end
    surfaces = load_cortical_surfaces(R.config.atlas);
    for m = 1:numel(values)
        draw_pair(values{m},brain{m}.pair.p_perm_fdr,ylabels{m},fullfile(folder,stems{m}), ...
            V.stat_cm.(R.config.name),V);
        t = -roi{m}.t_lmm(:,1);
        t(roi{m}.p_perm_fdr(:,1)>=V.map_q) = NaN;
        draw_map(surfaces,t,fullfile(folder,[stems{m} '_brain_task_minus_rest']),V);
    end
end
end

function draw_spectrum(R,folder,V)
fig = new_fig(V.spectrum_cm);
ax = axes(fig,'Position',axes_position(V.spectrum_cm,V.spectrum_margins_cm)); hold(ax,'on');
set(ax,'YScale','log');
x = R.freq(:);
[m,lower,upper]=bootstrap_spectrum(R.brain_psd);
for k = 1:2
    fill(ax,[x;flipud(x)],[lower(:,k);flipud(upper(:,k))], ...
        V.colors(k,:),'FaceAlpha',V.shade_alpha,'EdgeColor','none','HandleVisibility','off');
end
for k = 1:2
    plot(ax,x,m(:,k),'Color',V.colors(k,:),'LineWidth',V.line_width);
end
xline(ax,R.config.peak_frequency,':','HandleVisibility','off');
ticks = V.spectrum_ticks.(R.config.name);
set(ax,'XScale','log','XLim',[x(1) R.config.spectrum_max], ...
    'XTick',ticks,'XTickLabel',compose('%g',ticks),'XTickLabelRotation',0);
if strcmp(R.config.name,'HZNU')
    ax.XTickLabel = {'0.01','0.0172','0.05','0.10','0.25','0.50'};
end
xlabel(ax,'Frequency (Hz)'); ylabel(ax,'PSD ((%BOLD)^{2}/Hz)');
legend_names = R.config.condition_names;
if numel(R.config.sessions)>2
    legend_names{2} = sprintf('Task (%d-run mean)',numel(R.config.sessions)-1);
elseif strcmp(R.config.name,'HZNU')
    legend_names{2} = sprintf('Task (%s)',legend_names{2});
end
key = legend(ax,legend_names,'Location','northeast','Box','off','FontSize',V.legend_pt);
key.ItemTokenSize = [10 7];
style(ax,V);
export_png(fig,fullfile(folder,'A_raw_psd'),V.spectrum_cm,V);
end

function draw_pair(Y,q,yname,stem,size_cm,V)
fig = new_fig(size_cm);
ax = axes(fig,'Position',axes_position(size_cm,V.stat_margins_cm)); hold(ax,'on');
n = size(Y,1);
x = (1:2)+linspace(-.07,.07,n)';
plot(ax,x',Y','Color',V.paired_color,'LineWidth',V.paired_width);
for k = 1:2
    scatter(ax,x(:,k),Y(:,k),V.point_size,V.colors(k,:),'filled','MarkerFaceAlpha',.68);
    qtiles = prctile(Y(:,k),[25 50 75]);
    errorbar(ax,k,qtiles(2),qtiles(2)-qtiles(1),qtiles(3)-qtiles(2),'ko', ...
        'MarkerFaceColor','k','MarkerSize',V.summary_size,'LineWidth',V.summary_width,'CapSize',V.summary_cap);
end
span = max(Y,[],'all')-min(Y,[],'all');
y = max(Y,[],'all')+.10*span;
plot(ax,[1 1 2 2],y+[.025 0 0 .025]*span,'Color',[.35 .35 .35]);
pt = V.star_pt; offset = V.star_offset;
if q<.001, label='***'; elseif q<.01, label='**'; elseif q<.05, label='*';
else, label='ns'; pt=V.ns_pt; offset=V.ns_offset; end
text(ax,1.5,y+offset*span,label,'HorizontalAlignment','center','VerticalAlignment','bottom', ...
    'FontName',V.font,'FontSize',pt);
ylim(ax,[min(Y,[],'all')-.08*span y+.22*span]);
set(ax,'XLim',[.65 2.35],'XTick',1:2,'XTickLabel',V.pair_labels,'XTickLabelRotation',0);
ylabel(ax,yname); style(ax,V);
export_png(fig,stem,size_cm,V);
end

function draw_map(surfaces,t,stem,V)
fig = new_fig(V.map_cm);
for k = 1:4
    S = surfaces(1+mod(k-1,2));
    rgb = repmat([.8 .8 .8],numel(S.labels),1);
    rows = find(S.labels>0);
    values = t(S.labels(rows)+S.roi_offset);
    valid = isfinite(values);
    v = min(V.map_limit,max(-V.map_limit,values(valid)));
    idx = 1+round(255*(v+V.map_limit)/(2*V.map_limit));
    rgb(rows(valid),:) = V.colorbar(idx,:);
    ax = axes(fig,'Position',V.map_positions(k,:));
    patch(ax,'Vertices',S.vertices,'Faces',S.faces,'FaceVertexCData',rgb, ...
        'FaceColor','flat','EdgeColor','none','FaceLighting','gouraud', ...
        'AmbientStrength',.60,'DiffuseStrength',.50,'SpecularStrength',0);
    axis(ax,'equal'); axis(ax,'tight'); axis(ax,'off'); view(ax,V.map_angles(k),0);
    camlight(ax,'headlight'); material(ax,'dull');
end
export_png(fig,stem,V.map_cm,V);
end

function style(ax,V)
set(ax,'FontName',V.font,'FontSize',V.tick_pt,'Box','off','TickDir','out','LineWidth',.55);
ax.XLabel.FontSize = V.font_pt;
ax.YLabel.FontSize = V.font_pt;
end

function position = axes_position(size_cm,margin)
position = [margin(1:2),size_cm-margin(1:2)-margin(3:4)]./[size_cm size_cm];
end

function fig = new_fig(size_cm)
fig = figure('Visible','off','Units','centimeters','Position',[2 2 size_cm],'Color','w');
end

function export_png(fig,stem,size_cm,~)
export_panel(fig,[stem '.png'],size_cm);
close(fig);
end

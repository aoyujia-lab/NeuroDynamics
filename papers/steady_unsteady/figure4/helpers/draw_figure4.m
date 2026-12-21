function draw_figure4(section,varargin)
% Render Figure 4 main or supplementary (Flexible / Unsteady) panels.
if section == "main"
    draw_main(varargin{:});
elseif section == "supplement"
    draw_supplement(varargin{:});
elseif section == "uestc_effects"
    uestc_effects(varargin{:});
elseif section == "drift_control"
    drift_summary(varargin{:});
elseif section == "hznu"
    draw_hznu(varargin{:});
else
    error('Unknown Figure 4 section: %s',section);
end
end

function draw_hznu(HZ,H,metrics,runs,out)
V=map_style();
opengl software;
canonical=fullfile(out,'Main','Canonical');
flexible=fullfile(out,'Supplement','Flexible');
hznu_panels(HZ,1,runs,canonical,V,[4.14 1.77]);
hznu_panels(HZ,2,runs,flexible,V,[5.57 1.85]);
hznu_effects(H,metrics,runs,canonical);
end

function draw_main(R,HZ,U,H,activation,coupling,metrics,runs,out)
if ~isfolder(out), mkdir(out); end
V = map_style();
size_cm = [4.14 1.77];
opengl software;
uestc_panels(R,1,1,activation,coupling,out,V,size_cm);
hznu_panels(HZ,1,runs,out,V,size_cm);
uestc_effects(U,1,out);
drift_summary(R,out);
hznu_effects(H,metrics,runs,out);
draw_colorbars(out,V);
end

function draw_supplement(R,HZ,U,steady_activation,steady_coupling, ...
    canonical_activation,canonical_coupling,flexible_activation,flexible_coupling,out)
flex = fullfile(out,'Flexible');
unsteady = fullfile(out,'Unsteady');
if ~isfolder(flex), mkdir(flex); end
if ~isfolder(unsteady), mkdir(unsteady); end
V = map_style();
opengl software;
uestc_panels(R,1,2,steady_activation,steady_coupling,flex,V,[5.57 1.85]);
hznu_panels(HZ,2,1:6,flex,V,[5.57 1.85]);
draw_colorbars(flex,V);

uestc_panels(R,2,1,canonical_activation,canonical_coupling,unsteady,V,[4.14 1.77]);
uestc_panels(R,2,2,flexible_activation,flexible_coupling,unsteady,V,[4.14 1.77]);
uestc_effects(U,2,unsteady);
draw_colorbars(unsteady,V);
end

%% Panel groups
function uestc_panels(R,task,method,activation,coupling,folder,V,size_cm)
if ~isfolder(folder), mkdir(folder); end
surfaces = load_cortical_surfaces('Glasser');
models = {'canonical','flexible'};
frequency_bands = {'low','0p083','0p125','broad'};
style = panel_style();
if task == 1
    prefix = ['UESTC_' models{method}];
    stream = {'beta_0p083','beta_0p125'};
    color = style.colors([1 2],:);
else
    prefix = ['UESTC_Unsteady_' models{method}];
    stream = {'left','right'};
    color = style.colors([1 3],:);
end
for s = 1:2
    name = [prefix '_' stream{s}];
    a = activation(activation.Stream==s,:);
    t = a.t;
    t(a.q>=.05) = NaN;
    draw_surface_map(surfaces,t,V.map_limits(1),fullfile(folder,[name '_activation.png']),V);
    for b = 1:4
        c = coupling(coupling.Stream==s & coupling.Band==b,:);
        r = c.Pearson_r;
        r(c.q>=.05) = NaN;
        if task == 1
            stem = [name '_PSD_' frequency_bands{b} '_before_hrf'];
        else
            stem = [name '_PSD_' frequency_bands{b}];
        end
        draw_surface_map(surfaces,r,V.map_limits(2),fullfile(folder,[stem '.png']),V);
    end
end

states = (task-1)*2+(1:2);
M = R.method(method);
spectra = {M.power(:,:,states), M.fitted_ple(:,:,states), M.ple_removed(:,:,states)};
S = struct('freq',R.freq(:),'peaks',R.meta.peak_actual(:)', ...
    'ticks',[.01 .02 .04 .083 .125 .25], ...
    'tick_labels',{{'0.01','0.02','0.04','0.083','0.125','0.25'}},'max_freq',.25);
names = {'residual','fitted','deviation'};
for k = 1:3
    file = fullfile(folder,[prefix '_' names{k} '.png']);
    draw_spectrum(S,spectra{k},k==3,size_cm,[.12 .20 .835 .73],color,file);
end
end

function hznu_panels(HZ,method,runs,folder,V,size_cm,maps_only)
if ~isfolder(folder), mkdir(folder); end
surfaces = load_cortical_surfaces('Glasser');
models = {'canonical','flexible'};
for run = runs
    stem = sprintf('HZNU_%s_Run%d_',models{method},run);
    values = HZ.R(run);
    draw_surface_map(surfaces,values.act_map(:,method),V.map_limits(1),fullfile(folder,[stem 'activation.png']),V);
    draw_surface_map(surfaces,values.corr_map(:,method),V.map_limits(2),fullfile(folder,[stem 'correlation.png']),V);
end
if nargin == 7 && maps_only, return; end
hznu_spectra(HZ,method,runs,folder,size_cm);
end

function hznu_spectra(HZ,method,runs,folder,size_cm)
% Average positive PSD estimates across runs on their original scale.
spectra = cat(6,HZ.R(runs).brain_spectra);
for k = 1:numel(runs)
    spectra(:,~HZ.R(runs(k)).eligible,:,:,:,k) = NaN;
end
spectra = mean(spectra(:,:,:,:,method,:),6,'omitnan');
S = struct('freq',HZ.freq(:),'peaks',1/58,'ticks',[.01 1/58 .05 .10 .25 .50], ...
    'tick_labels',{{'0.01','0.0172','0.05','0.10','0.25','0.50'}},'max_freq',.50);
models = {'canonical','flexible'};
names = {'residual','fitted','deviation'};
style = panel_style();
for k = 1:3
    stem = sprintf('HZNU_%s_Run%d_to_%d_%s.png',models{method},runs(1),runs(end),names{k});
    draw_spectrum(S,spectra(:,:,:,k),k==3,size_cm,[.12 .20 .835 .73], ...
        style.colors([1 2],:),fullfile(folder,stem));
end
end

function uestc_effects(T,task,folder)
psd = extract_effects(T,["raw_0p083","raw_0p125","raw_low","raw_broad"]);
deviation = extract_effects(T,["deviation_0p083","deviation_0p125","deviation_low","deviation_broad"]);
psd(:,:,1:3)=1000*psd(:,:,1:3);
deviation(:,:,1:3)=1000*deviation(:,:,1:3);
ple = extract_effects(T,["background","exponent"]);
bands = {'0.083 Hz','0.125 Hz','0.01–0.04 Hz','0.0625–0.25 Hz'};
groups = {psd,deviation,ple};
labels = {bands,bands,{'Background','Exponent'}};
stems = ["residual_PSD","deviation_from_PLE","PLE_parameters"];
tasks = ["Steady","Unsteady"];
sizes = [6.8 4.4;6.8 4.4;6.8 3.8];
xlabels = [tasks(task)+" − Rest (10^{-3} (%BOLD)^{2})", ...
    tasks(task)+" − Rest (10^{-3} (%BOLD)^{2})",tasks(task)+" − Rest"];
for k = 1:3
    [limits,ticks] = effect_axis(groups{k});
    file = fullfile(folder,"UESTC_"+tasks(task)+"_"+stems(k)+".png");
    compact_forest(groups{k},labels{k},sizes(k,:),limits,ticks,xlabels(k),file);
end
end

function hznu_effects(T,metrics,runs,folder)
stems = {'residual','deviation','background','exponent'};
for k = 1:numel(metrics)
    D = zeros(numel(runs),2,4);
    for j = 1:numel(runs)
        D(j,:,:) = extract_effects(T(T.Run==runs(j),:),metrics(k));
    end
    if k<=2, D(:,:,1:3)=1000*D(:,:,1:3); end
    show_runs = mod(k,2)==1;
    file = fullfile(folder,['HZNU_paired_' stems{k} '.png']);
    draw_runs(D,runs,show_runs,file);
end
end

function drift_summary(R,folder)
% Export the four paired comparisons used with the linear-drift control.
folder = fullfile(folder,'Linear_drift_control');
M = R.method(1);
colors = [.42 .47 .52;.16 .34 .76];
cm = [5.1 4.3];
keys = [1 7 8 9];
titles = {'0.01–0.04 Hz · PSD','0.01–0.04 Hz · Deviation','0.083 Hz · Deviation','0.125 Hz · Deviation'};
ylabels = repmat({'10^{-3} (%BOLD)^{2}'},1,4);
for k = 1:4
    fig = new_figure(cm);
    values = 1000*squeeze(M.values(keys(k),:,1:2));
    ax = axes(fig,'Position',[.24 .20 .71 .68]); hold(ax,'on');
    n = size(values,1); x = (1:2)+linspace(-.025,.025,n)';
    plot(ax,x',values','Color',[.82 .85 .89],'LineWidth',.35);
    for condition = 1:2
        scatter(ax,x(:,condition),values(:,condition),4,colors(condition,:),'filled','MarkerFaceAlpha',.55);
    end
    quartile = prctile(values,[25 50 75],1);
    errorbar(ax,1:2,quartile(2,:),quartile(2,:)-quartile(1,:),quartile(3,:)-quartile(2,:), ...
        'ko','MarkerFaceColor','k','MarkerSize',2.5,'LineWidth',.8,'CapSize',3);
    q = M.brain_stats.q_perm(keys(k),1); stars = repmat('*',1,sum(q<[.05 .01 .001]));
    if isempty(stars), stars = 'ns'; end
    title(ax,[titles{k} '  ' stars],'FontSize',5.8,'FontWeight','normal');
    set(ax,'XLim',[.7 2.3],'XTick',1:2,'XTickLabel',{'Rest','Steady'}, ...
        'FontName','Arial','FontSize',5.5,'LineWidth',.6,'Box','off','TickDir','out');
    ylabel(ax,ylabels{k},'FontSize',6.5);
    stems = ["low_residual","low_deviation","0p083_deviation","0p125_deviation"];
    save_png(fig,fullfile(folder,stems(k)+".png"),cm);
end
end

%% Shared drawing primitives
function out = extract_effects(T,keys)
out = zeros(numel(keys),2,4);
for i = 1:numel(keys)
    methods = string(T.HRF);
    for m = 1:2
        prefix = ["Canonical","Flexible"];
        row = T(T.Metric==keys(i) & startsWith(methods,prefix(m)),:);
        assert(height(row)==1,'Missing or ambiguous estimate for %s.',keys(i));
        out(i,m,:) = [row.Estimate row.CI_low row.CI_high row.q_permutation];
    end
end
end

function compact_forest(D,labels,cm,limits,ticks,xlabel_text,file)
fig = new_figure(cm);
ax = axes(fig,'Position',[.35 .20 .625 .65]); hold(ax,'on');
compact_effect_axes(ax,D,labels,limits,ticks);
xlabel(ax,xlabel_text,'FontSize',6.5);
save_png(fig,file,cm);
end

function compact_effect_axes(ax,D,labels,limits,ticks)
n=size(D,1);
xline(ax,0,'--','Color',[.69 .73 .77],'LineWidth',.45);
for row = 1:n-1, yline(ax,row+.5,'Color',[.93 .94 .96],'LineWidth',.35); end
colors = [.13 .32 .62;.73 .33 .14]; markers = {'o','d'}; offset = [-.17 .17];
h = gobjects(2,1);
for row = 1:n
    for m = 1:2
        a = squeeze(D(row,m,:)); y = row+offset(m);
        plot(ax,a(2:3),[y y],'-','Color',colors(m,:),'LineWidth',.66);
        face = 'none'; if m==1, face = colors(m,:); end
        marker = plot(ax,a(1),y,markers{m},'Color',colors(m,:),'MarkerFaceColor',face, ...
            'MarkerSize',3,'LineWidth',.65);
        if row==1, h(m)=marker; end
        count = sum(a(4)<[.05 .01 .001]);
        if count>0
            text(ax,a(3)+.02*diff(limits),y,repmat('*',1,count),'FontName','Arial', ...
                'FontSize',5.8,'FontWeight','bold','Color',colors(m,:),'VerticalAlignment','middle');
        end
    end
end
set(ax,'YDir','reverse','YLim',[.45 n+.55],'YTick',1:n,'YTickLabel',labels, ...
    'XLim',limits,'XTick',ticks,'FontName','Arial','FontSize',5.4,'TickDir','out', ...
    'TickLength',[.02 .02],'LineWidth',.45,'Box','off');
legend(ax,h,{'Canonical HRF','Flexible HRF'},'Location','northoutside', ...
    'Orientation','horizontal','FontSize',6,'Box','off');
end

function [limits,ticks]=effect_axis(D)
range=[min(0,min(D(:,:,2),[],'all','omitnan')),max(0,max(D(:,:,3),[],'all','omitnan'))];
span=max(diff(range),1e-8);
unit=10^floor(log10(span/4));
multipliers=[1 2 5 10];
step=unit*multipliers(find(unit*multipliers>=span/4,1));
ticks=ceil(range(1)/step)*step:step:floor(range(2)/step)*step;
limits=range+[-.09 .22]*span;
end

function draw_runs(D,runs,show_runs,file)
size_cm = [2.61 2.83];
fig = new_figure(size_cm);
ax = axes(fig,'Position',[.17 .127 .785 .843]);
hold(ax,'on');
[limits,ticks] = effect_axis(D);
span = diff(limits);
xlim(ax,limits);
ylim(ax,[.42 numel(runs)+.56]);
xline(ax,0,'--','Color',[.59 .63 .68],'LineWidth',.45);
for j = 1:numel(runs)-1
    yline(ax,j+.5,'Color',[.92 .93 .95],'LineWidth',.35);
end
colors = [.13 .32 .62; .73 .33 .14];
offset = [-.17 .17];
markers = {'o','d'};
faces = {colors(1,:),'none'};
for j = 1:numel(runs)
    for m = 1:2
        d = squeeze(D(j,m,:));
        y = j+offset(m);
        plot(ax,d(2:3),[y y],'-','Color',colors(m,:),'LineWidth',.66);
        plot(ax,d(1),y,markers{m},'MarkerFaceColor',faces{m},'Color',colors(m,:), ...
            'MarkerSize',2.65,'LineWidth',.55);
        stars = sum(d(4)<[.05 .01 .001]);
        if stars>0
            text(ax,d(3)+.028*span,y,repmat('*',1,stars),'Color',colors(m,:), ...
                'FontName','Arial','FontSize',5.45,'FontWeight','bold','VerticalAlignment','middle');
        end
    end
end
set(ax,'YDir','reverse','FontName','Arial','FontSize',5.25,'XTick',ticks,'XTickLabelRotation',0, ...
    'YTick',1:numel(runs),'TickDir','out','LineWidth',.45,'TickLength',[.02 .02],'Box','off','YColor',[.18 .22 .28]);
if show_runs
    ax.YTickLabel = compose('R%d',runs);
else
    ax.YColor = 'none';
end
save_png(fig,file,size_cm);
end

function draw_spectrum(S,data,is_deviation,size_cm,position,color,file)
fig = new_figure(size_cm);
ax = axes(fig,'Position',position);
hold(ax,'on');
if ~is_deviation, set(ax,'YScale','log'); end
f = S.freq;
[avg,lower,upper] = bootstrap_spectrum(data);
for s = 1:2
    fill(ax,[f;flipud(f)],[lower(:,s);flipud(upper(:,s))], ...
        color(s,:),'EdgeColor','none','FaceAlpha',.14);
end
for peak = S.peaks
    xline(ax,peak,':','Color',[.73 .75 .78],'LineWidth',.45);
end
if is_deviation, yline(ax,0,':','Color',[.73 .75 .78],'LineWidth',.45); end
for s = 1:2, plot(ax,f,avg(:,s),'Color',color(s,:),'LineWidth',.91); end
set(ax,'XScale','log','XLim',[f(1) S.max_freq],'XTick',S.ticks,'XTickLabel',S.tick_labels, ...
    'FontName','Arial','FontSize',6.15,'Box','off','TickDir','out','TickLength',[.013 .013], ...
    'LineWidth',.55,'XColor',[.17 .20 .24],'YColor',[.17 .20 .24]);
ax.XAxis.FontSize = 5.0;
xtickangle(ax,0);
if S.max_freq == .25
    % Offset the adjacent 0.083/0.125 labels without moving their ticks.
    ax.XTickLabel = repmat({''},size(S.ticks));
    x = log(S.ticks/f(1))/log(S.max_freq/f(1));
    x(4:5) = x(4:5)+[-.015 .015];
    for j = 1:numel(x)
        text(ax,x(j),-.067,S.tick_labels{j},'Units','normalized','FontName','Arial', ...
            'FontSize',ax.XAxis.FontSize,'Color',ax.XColor,'HorizontalAlignment','center', ...
            'VerticalAlignment','top','Clipping','off');
    end
end
if is_deviation
    lo = min(lower,[],'all');
    hi = max(upper,[],'all');
    ylim(ax,[lo hi]+[-.04 .04]*(hi-lo));
end
if isfield(S,'shade_hznu_band') && S.shade_hznu_band, shade_hznu_task_band(ax); end
save_png(fig,file,size_cm);
end

function shade_hznu_task_band(ax)
% Rounded display bounds for the HZNU task band, in Hz.
edges = [33.5 36.5]/2048;
limits = ylim(ax);
ylim(ax,limits);
band = patch(ax,edges([1 2 2 1]),limits([1 1 2 2]),[.89 .91 .94], ...
    'EdgeColor','none','HandleVisibility','off','HitTest','off');
uistack(band,'bottom');
end

function draw_surface_map(surfaces,values,limit,file,V)
fig = new_figure(V.map_cm);
for k = 1:4
    h = 1+mod(k-1,2);
    surf = surfaces(h);
    rgb = repmat(V.gray,numel(surf.labels),1);
    face = find(surf.labels>0);
    val = values(surf.labels(face)+surf.roi_offset);
    face = face(isfinite(val));
    val = max(-limit,min(limit,val(isfinite(val))));
    index = 1+round((size(V.colors,1)-1)*(val+limit)/(2*limit));
    rgb(face,:) = V.colors(index,:);
    ax = axes(fig,'Position',V.views_position(k,:));
    patch(ax,'Vertices',surf.vertices,'Faces',surf.faces,'FaceVertexCData',rgb,'FaceColor','flat', ...
        'EdgeColor','none','FaceLighting','gouraud','AmbientStrength',.60,'DiffuseStrength',.50,'SpecularStrength',0);
    axis(ax,'equal'); axis(ax,'tight'); axis(ax,'off');
    view(ax,V.views(k),0); camlight(ax,'headlight'); material(ax,'dull');
end
save_png(fig,file,V.map_cm);
end

function draw_colorbars(folder,V)
names = {'activation_colorbar','correlation_colorbar'};
for k = 1:2
    fig = new_figure([3.2 .10]);
    ax = axes(fig,'Position',[0 0 1 1]);
    image(ax,permute(V.colors,[3 1 2]));
    axis(ax,'off');
    save_png(fig,fullfile(folder,[names{k} '.png']),[3.2 .10]);
end
end

function V = map_style()
V.font = 'Arial';
V.ink = [.12 .17 .24];
V.gray = [.8 .8 .8];
V.rest = [.42 .47 .52];
V.task = [.16 .34 .76];
V.colors = interp1(linspace(0,1,5), ...
    [.02 .22 .60; .08 .45 .76; .96 .96 .96; .94 .36 .12; .65 .02 .08],linspace(0,1,256));
V.map_limits = [15 1];
V.map_cm = [3.15 2.05];
V.spectrum_cm = [6 4.25];
V.stat_cm = [4.45 3.45];
V.dpi = 600;
V.views = [-90 90 90 -90];
V.views_position = [.005 .505 .49 .49; .505 .505 .49 .49; .005 .005 .49 .49; .505 .005 .49 .49];
V.ticks = [.01 .018 .05 .10 .25 .50];
V.ticks_labels = {'0.01','0.018','0.05','0.10','0.25','0.50'};
V.stat_titles = {'Off-task low band · Residual PSD','~0.018 Hz · Residual PSD','Broad band · Residual PSD', ...
    'PLE background','Spectral exponent','Off-task low band · Deviation','~0.018 Hz · Deviation','Broad band · Deviation'};
V.stat_labels = {'ln(mean residual PSD)','ln(mean residual PSD)','ln(mean residual PSD)', ...
    'Fitted ln PSD','PLE exponent','ln(P / P_{PLE})','ln(P / P_{PLE})','ln(P / P_{PLE})'};
V.stat_keys = {'raw_low_off_task','raw_task_0p018','raw_broad','background','exponent', ...
    'deviation_low_off_task','deviation_task_0p018','deviation_broad'};
V.spectrum_titles = {'Residual PSD','Fitted PLE background','Frequency-specific deviation'};
V.spectrum_labels = {'ln residual PSD','Fitted ln PSD','ln PSD − fitted ln PSD'};
V.spectrum_keys = {'residual_PSD','fitted_PLE','frequency_deviation'};
end

function fig = new_figure(size_cm)
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 size_cm]);
end

function save_png(fig,file,size_cm)
export_panel(fig,file,size_cm);
close(fig);
end

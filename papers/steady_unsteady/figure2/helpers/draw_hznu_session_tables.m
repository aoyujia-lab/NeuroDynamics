function draw_hznu_session_tables(S,folder)
if ~isfolder(folder), mkdir(folder); end
windows=S.windows; nRun=S.nRun; nMetric=S.nMetric; nWindow=S.nWindow;
selected_windows=S.selected_windows; estimate=S.estimate; q=S.q; run_labels=S.run_labels;

V.font = 'Arial';
V.body_pt = 5.2;
V.header_color = [.88 .92 .96];
V.row_color = [.95 .96 .98];
V.ink = [.10 .16 .23];
V.significant = [.08 .31 .57];
V.size_cm = [8.65 4.55];
V.resolution = 600;

if ismember(1,selected_windows)
    full = cell(nRun,nMetric);
    for r = 1:nRun
        for m = 1:nMetric
            scale = 1+999*ismember(m,[1 4]);
            full{r,m} = stat_text(scale*estimate(r,1,m),q(r,1,m));
        end
    end
    full_headers = {{'Power','×10^{-3}'},{'PLE','background'},{'PLE','exponent'},{'Peak dev.','×10^{-3}'}};
    draw_table(full,run_labels,full_headers,squeeze(q(:,1,:))<.05, ...
        fullfile(folder,'HZNU_task_sessions_full.png'),V);
end

if any(selected_windows>1)
    matched = cell(nRun,2*(nWindow-1));
    sig = false(size(matched));
    headers = cell(1,size(matched,2));
    for w = 2:nWindow
        cols = 2*(w-2)+(1:2);
        headers(cols) = {{windows{w},'Power ×10^{-3}'},{windows{w},'Dev. ×10^{-3}'}};
        for r = 1:nRun
            matched(r,cols) = {stat_text(1000*estimate(r,w,1),q(r,w,1)),stat_text(1000*estimate(r,w,4),q(r,w,4))};
            sig(r,cols) = [q(r,w,1) q(r,w,4)]<.05;
        end
    end
    draw_table(matched,run_labels,headers,sig, ...
        fullfile(folder,'HZNU_task_sessions_duration_matched.png'),V);
end
end

function lines = stat_text(estimate,q)
lines = {sprintf('%+.3f',estimate),sprintf('q=%.3g',q)};
end

function draw_table(values,runs,headers,sig,file,V)
fig = figure('Visible','off','Units','centimeters','Position',[2 2 V.size_cm],'Color','w');
ax = axes(fig,'Position',[0 0 1 1],'XLim',[0 1],'YLim',[0 1],'Visible','off'); hold(ax,'on');
edges = [.025 linspace(.215,.975,numel(headers)+1)];
centers = (edges(1:end-1)+edges(2:end))/2;
row_height = .95/(numel(runs)+1);
top = .975;
rectangle(ax,'Position',[edges(1) top-row_height diff(edges([1 end])) row_height], ...
    'FaceColor',V.header_color,'EdgeColor','none');
headings = [{'Task session'},headers];
for c = 1:numel(headings)
    text(ax,centers(c),top-row_height/2,headings{c},'Interpreter','tex','FontName',V.font,'FontSize',V.body_pt, ...
        'HorizontalAlignment','center','FontWeight','bold','Color',V.ink);
end
for r = 1:numel(runs)
    y = top-(r+1)*row_height;
    if mod(r,2)==1
        rectangle(ax,'Position',[edges(1) y diff(edges([1 end])) row_height], ...
            'FaceColor',V.row_color,'EdgeColor','none');
    end
    text(ax,centers(1),y+row_height/2,runs{r},'FontName',V.font,'FontSize',V.body_pt, ...
        'HorizontalAlignment','center','Color',V.ink);
    for c = 1:numel(headers)
        color = V.ink; weight = 'normal';
        if sig(r,c), color = V.significant; weight = 'bold'; end
        text(ax,centers(c+1),y+row_height/2,values{r,c},'FontName',V.font,'FontSize',V.body_pt, ...
            'HorizontalAlignment','center','Color',color,'FontWeight',weight);
    end
end
export_panel(fig,file,V.size_cm);
close(fig);
end

function [T,sites,power] = figure7_s20(control,random,out,plotPanel)
% Summarize S20 from the published workbook or two simulation archives.
paper = fileparts(fileparts(fileparts(mfilename('fullpath'))));
oldPath = path;
restore = onCleanup(@()path(oldPath));
addpath(fullfile(paper,'figure7','network','funcs'));
[mask,sites,base] = figure7_random_sites();
bands = ["0.083 Hz";"0.125 Hz"];
seedNames = compose("Seed_%02d",1:20);
if random==""
    assert(control=="",'For S20, supply both ControlResults and RandomResults or neither.');
    book = fullfile(paper,'Source Data by Figure','Supplementary Figure 20.xlsx');
    observed = readtable(book,'Sheet','Random sites','TextType','string');
    assert(isequal(observed,sites),'The published sites differ from the seeded layouts.');
    power = readtable(book,'Sheet','Random power','TextType','string');
    published = readtable(book,'Sheet','Change in power','TextType','string');
    T = published(published.Input=="VIS/SMN",:);
    assert(height(T)==12 && height(published)==16);
else
    R = figure7_sc_archive(control);
    assert(isequal(find(base),R.SC.input_ids{1}(:)));
    T = control_contrasts(R,bands,seedNames);
    power = random_power(R,mask,random,bands);
end
assert(height(power)==40 && all(isfinite(power{:,3:5}),'all'));
for b = 1:2
    P = sortrows(power(power.Band==bands(b),:),'NoiseSeed');
    assert(isequal(P.NoiseSeed,(1:20)'),'Expected 20 matched seeds per band.');
    for task = ["Steady","Unsteady"]
        T = [T; contrast(task,1,bands(b),P.(task)-P.Rest,"Random",seedNames)]; %#ok<AGROW>
    end
end
% Paired, pointwise 95% intervals. The constant is tinv(0.975,19).
values = T{:,seedNames};
assert(all(isfinite(values),'all'));
T.Mean = mean(values,2);
halfWidth = 2.093024054408263*std(values,0,2)/sqrt(20);
T.CI95_low = T.Mean-halfWidth;
T.CI95_high = T.Mean+halfWidth;
if random==""
    keys = {'Condition','SC','Band','Input'};
    [found,loc] = ismember(T(:,keys),published(:,keys),'rows');
    assert(all(found) && numel(unique(loc))==16 && ...
        max(abs(T{:,4:26}-published{loc,4:26}),[],'all')<1e-19, ...
        'Published S20 contrasts or intervals disagree with seed-level data.');
end
if out~=""
    if ~isfolder(out), mkdir(out); end
    writetable(T,fullfile(out,'s20_contrasts.tsv'),'FileType','text','Delimiter','\t');
    writetable(power,fullfile(out,'s20_random_power.tsv'),'FileType','text','Delimiter','\t');
    writetable(sites,fullfile(out,'s20_random_sites.tsv'),'FileType','text','Delimiter','\t');
end
if plotPanel, draw_s20(T,bands,out); end
end

function T = control_contrasts(R,bands,seedNames)
T = table();
tasks = ["Steady","Unsteady"];
for b = 1:2
    for sc = 1:3
        for c = 1:2
            job = find(R.J.SC==sc & R.J.Protocol==c+1 & R.J.InputSet==1);
            assert(isscalar(job) && R.J.InputAmplitude(job)==.25);
            rest = R.plan.baseline(job);
            assert(R.J.SC(rest)==sc && R.J.Protocol(rest)==1 && R.J.InputAmplitude(rest)==0);
            delta = R.class_power(job,:,b,2)-R.class_power(rest,:,b,2);
            T = [T; contrast(tasks(c),sc,bands(b),delta,"VIS/SMN",seedNames)]; %#ok<AGROW>
        end
    end
end
end

function row = contrast(task,sc,band,delta,input,seedNames)
row = table(task,sc,band,0,0,0, ...
    'VariableNames',{'Condition','SC','Band','Mean','CI95_low','CI95_high'});
row = [row array2table(delta(:)','VariableNames',seedNames)];
row.Input = input;
end

function power = random_power(R,mask,folder,bands)
% Integrate the same three periodogram bins as figure7_measure.
values = zeros(40,3);
for seed = 1:20
    for c = 1:3
        file = fullfile(folder,sprintf('seed_%02d_c%d.mat',seed,c));
        Y = figure7_read_random_run(file,seed,c,mask(:,seed));
        Y = Y(:,~mask(:,seed));
        [psd,f] = periodogram(Y-mean(Y,1),[],R.F.nfft,R.C.data.FS);
        for b = 1:2
            [~,center] = min(abs(f-R.F.target_frequencies(b)));
            bins = center+(-1:1);
            assert(max(abs(f(bins)-reshape(R.freq(R.bands{b}),[],1)))<1e-12);
            values(seed+20*(b-1),c) = mean(sum(psd(bins,:),1)*R.df);
        end
    end
end
power = table(repmat((1:20)',2,1),repelem(bands,20),values(:,1),values(:,2),values(:,3), ...
    'VariableNames',{'NoiseSeed','Band','Rest','Steady','Unsteady'});
end

function draw_s20(T,bands,out)
fig = figure('Color','w','Position',[80 80 940 380],'Visible','off');
if out~=""
    closeFigure = onCleanup(@()close(fig));
end
layout = tiledlayout(fig,1,2,'Padding','compact','TileSpacing','compact');
limits = 1e6*[min([0;T.CI95_low]) max([0;T.CI95_high])];
padding = .06*diff(limits);
colors = [.13 .35 .68; .79 .28 .17];
tasks = ["Steady","Unsteady"];
for b = 1:2
    ax = nexttile(layout);
    hold(ax,'on');
    yline(ax,0,'Color',[.5 .5 .5],'HandleVisibility','off');
    for c = 1:2
        rows = T(T.Band==bands(b) & T.Condition==tasks(c),:);
        x = rows.SC + 3*(rows.Input=="Random") + .18*(2*c-3);
        errorbar(ax,x,1e6*rows.Mean,1e6*(rows.Mean-rows.CI95_low), ...
            1e6*(rows.CI95_high-rows.Mean),'o','Color',colors(c,:), ...
            'MarkerFaceColor',colors(c,:),'LineWidth',1.3,'DisplayName',tasks(c));
    end
    xlim(ax,[.5 4.5]);
    ylim(ax,limits+[-padding padding]);
    ax.YAxis.Exponent = 0;
    xticks(ax,1:4);
    xticklabels(ax,{'Empirical','Zero SC','Shuffled SC','Random sites'});
    title(ax,bands(b));
    ylabel(ax,'Task - Rest (10^{-6} BOLD^{2})');
    if b==1, legend(ax,'Location','best','Box','off'); end
end
if out==""
    set(fig,'Visible','on');
else
    exportgraphics(fig,fullfile(out,'S20.pdf'),'ContentType','vector');
end
end

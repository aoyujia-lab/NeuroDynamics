function draw_hznu_additive(D,T,out)
% Match the nine individual picture frames in the reordered S12 and S13C.
T=T(T.Dataset=="HZNU",:);
assert(height(T)==15 && nnz(D.masks)==3);
colors=[.39 .46 .55;.16 .16 .16;.14 .33 .80];
f=D.f; m=D.masks; df=f(2)-f(1);
unit='(%BOLD)^{2}';
for field=["raw","fit","dev","fraction"]
    frac=field=="fraction";
    if frac
        sz=[2000 657]; pos=[.14 .24 .82 .70]; path=fullfile(out,'S13','Auditory.png');
    else
        sz=[1452 864]; pos=[.18 .20 .77 .74]; path=fullfile(out,'S12',field+".png");
    end
    fig=panel(sz,pos,10.5);
    [mu,lo,hi]=bootstrap_spectrum(D.(field));
    for j=1:3
        fill([f;flipud(f)],[lo(:,j);flipud(hi(:,j))],colors(j,:), ...
            'FaceAlpha',.14,'EdgeColor','none');
    end
    style=["-","--","-"];
    for j=1:3
        lines(j)=plot(f,mu(:,j),style(j),'LineWidth',1.25,'Color',colors(j,:)); %#ok<AGROW>
    end
    set(gca,'XScale','log','XLim',[f(1) .5],'XTick',[.01 1/58 .05 .1 .25 .5], ...
        'XTickLabel',{'.01','.0172','.05','.10','.25','.50'});
    if field~="dev"
        set(gca,'YScale','log','YTick',[.01 .02 .05 .1 .2 .5 1 2 5 10], ...
            'YTickLabel',{'.01','.02','.05','.1','.2','.5','1','2','5','10'},'YMinorTick','off');
    end
    set(gca,'XMinorTick','off');
    xlabel('Frequency (Hz)');
    if frac
        ylabel('Power (% per bin)');
        orient='horizontal';
    else
        ylabel(['PSD (' unit '/Hz)']);
        orient='vertical';
    end
    legend(lines,["Rest","Additive","Task"],'Location','northeast','Orientation',orient, ...
        'Box','off','FontSize',9);
    finish(fig,path,sz);
end
[~,amp,chi]=fit_linear_power_law(reshape(D.raw,numel(f),[]),log(f/exp(mean(log(f(~m))))),~m);
data={1000*df*squeeze(sum(D.raw(m,:,:),1)),reshape(amp,[],3),reshape(chi,[],3), ...
    1000*df*squeeze(sum(D.dev(m,:,:),1)),squeeze(sum(D.fraction(m,:,:),1))};
scale=["Absolute","Background","Background","Deviation","Fractional"];
metric=["0.0172","Level","Exponent","0.0172","0.0172"];
labels={['10^{-3} ' unit],['PSD (' unit '/Hz)'],'Exponent',['10^{-3} ' unit],'Power (%)'};
for k=1:5
    if k==5
        sz=[1544 657]; pos=[.20 .18 .76 .77]; path=fullfile(out,'S13','Auditory_0.0172.png');
    else
        sz=[1088 850]; pos=[.20 .18 .76 .77]; path=fullfile(out,'S12',scale(k)+"_"+metric(k)+".png");
    end
    fig=panel(sz,pos,10.5);
    y=data{k};
    x=(1:3)+linspace(-.08,.08,size(y,1))';
    plot(x',y','Color',[.84 .86 .89],'LineWidth',.55);
    for j=1:3, scatter(x(:,j),y(:,j),14,colors(j,:),'filled','MarkerFaceAlpha',.8); end
    u=prctile(y,[25 50 75],1);
    errorbar(1:3,u(2,:),u(2,:)-u(1,:),u(3,:)-u(2,:),'ko', ...
        'MarkerFaceColor','k','LineWidth',1.5,'MarkerSize',5);
    a=T(T.Scale==scale(k) & T.Metric==metric(k),:);
    pairs=[1 2;2 3;1 3];
    names=["Model - Rest","Task - Model","Task - Rest"];
    top=max(y(:)); span=top-min(y(:));
    for j=1:3
        q=a.BHq(a.Pair==names(j)); assert(isscalar(q) && isfinite(q));
        level=top+(.03+.20*j)*span;
        plot(pairs(j,:),[level level],'k-','LineWidth',.6);
        codes=["ns","*","**","***"];
        text(mean(pairs(j,:)),level+.08*span,codes(1+sum(q<[.05 .01 .001])), ...
            'HorizontalAlignment','center','FontName','Arial','FontSize',10);
    end
    xticks(1:3); xticklabels(["Rest","Additive","Task"]); xlim([.6 3.4]);
    ylim([min(y(:))-.10*span top+.78*span]); ylabel(labels{k});
    finish(fig,path,sz);
end
end

function fig=panel(sz,pos,pt)
fig=figure('Visible','off','Color','w','Units','inches','Position',[1 1 sz/300]);
axes(fig,'Position',pos,'FontName','Arial','FontSize',pt,'Box','off','TickDir','out', ...
    'LineWidth',.8,'LabelFontSizeMultiplier',1);
hold on
end

function finish(fig,path,sz)
folder=fileparts(path);
if ~isfolder(folder),mkdir(folder);end
set(fig,'PaperUnits','inches','PaperPosition',[0 0 sz/300],'PaperSize',sz/300);
print(fig,char(path),'-dpng','-r300');
close(fig);
end

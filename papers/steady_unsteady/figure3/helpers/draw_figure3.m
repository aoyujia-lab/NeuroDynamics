function draw_figure3(spec,stats,regional,effects,scan,summary,example,panels,section)
% Export one PNG per plot. The Figure 3 control is drawn with the UESTC surrogate analysis.
main=fullfile(panels,'Main');
supp=fullfile(panels,'Supplement');
V=spectral_plot_style(params_main());
tasks=["Steady","Unsteady","Auditory"];
if section=="main"
    names=["Rest","Response","Sum"];
    for j=1:3
        fig=canvas();
        plot((0:size(example,1)-1)*2,example(:,j),'Color',V.colors(2,:));
        xlabel('Time (s)'); ylabel('% BOLD');
        finish(fig,main,"A_"+names(j),[9 3]);
    end

    surfaces=load_cortical_surfaces('Glasser');
    V.map_limit=8;
    colors=interp1(linspace(0,1,5),V.map_anchors,linspace(0,1,V.map_ncolors));
end

for idx=1:numel(spec)
    D=spec(idx);
    k=idx;
    if section=="hznu", k=3; end
    c=V.colors(2,:);
    if k==2, c=V.colors(3,:); end
    palette=[V.colors(1,:);.16 .16 .16;c];
    if section=="main"
        curves(D,"raw",palette,tasks(k),main,"B_"+tasks(k));
        rows=regional(regional.Condition==tasks(k),:);
        v=rows.PairedT;
        v(rows.BHq>=.05)=NaN;
        fig=canvas();
        plot_cortical_views(fig,surfaces,v,colors,V);
        finish(fig,main,"C_"+tasks(k),[5 3.5]);

        T=effects(effects.Dataset==D.dataset,:);
        fig=canvas();
        xline(0,':'); hold on
        for i=1:height(T)
            plot([T.dz_low(i) T.dz_high(i)],[i i],'-','Color',c);
            face=c;
            if T.BHq(i)>=.05, face='w'; end
            plot(T.Cohen_dz(i),i,'o','Color',c,'MarkerFaceColor',face);
        end
        set(gca,'YTick',1:height(T),'YTickLabel',T.Scale+" "+T.Metric,'YDir','reverse');
        ylim([.5 height(T)+.5]); xlabel('Observed minus model (Cohen''s d_z)');
        finish(fig,main,"D_"+tasks(k),[12 7]);
        continue
    elseif k==3
        draw_hznu_additive(D,stats,supp);
        continue
    end
    folder=fullfile(supp,'S13');
    curves(D,"fraction",palette,tasks(k),folder,tasks(k));
    for j=1:numel(D.labels)
        y=squeeze(sum(D.fraction(D.masks(:,j),:,:),1));
        rows=stats.Dataset==D.dataset & stats.Scale=="Fractional" & stats.Metric==D.labels(j);
        paired(y,stats.BHq(rows),palette,tasks(k),"Fractional power (%)",folder,tasks(k)+"_"+D.labels(j));
    end
end
if section=="main" || section=="hznu", return; end
fig=canvas();
x=scan.Imposed_pct;
fill([x;flipud(x)],[scan.CI_low_pp;flipud(scan.CI_high_pp)],[.9 .84 .94],'EdgeColor','none');
hold on
plot(x,scan.Change_pp,'-o','Color',[.55 .28 .64]);
yline(summary.Observed_change_pp,'--','Observed Steady','Color',V.colors(2,:));
xline(summary.Reduction_pct,':',sprintf('%.2f%%',summary.Reduction_pct));
xlabel('Low-frequency reduction (%)'); ylabel('Change from Rest (pp)');
finish(fig,folder,'D_reduction',[9 6]);
end

function curves(D,field,palette,task,folder,name)
fig=canvas();
hold on
f=D.f;
[mu,lo,hi]=bootstrap_spectrum(D.(field));
if field=="raw" && D.dataset~="HZNU"
    use=D.masks(:,1);
    fill([f(use);flipud(f(use))],[mu(use,2);flipud(mu(use,3))], ...
        palette(3,:),'FaceAlpha',.3,'EdgeColor','none');
else
    for j=1:3
        fill([f;flipud(f)],[lo(:,j);flipud(hi(:,j))],palette(j,:),'FaceAlpha',.13,'EdgeColor','none');
    end
end
styles=["-","--","-"];
for j=1:3
    lines(j)=plot(f,mu(:,j),styles(j),'LineWidth',1.1,'Color',palette(j,:));
end
set(gca,'XScale','log','XLim',[f(1) f(end)]);
if field~="dev", set(gca,'YScale','log'); end
legend(lines,["Rest","Additive",task],'Location','best','Box','off');
xlabel('Frequency (Hz)');
if field=="fraction", ylabel('Fractional power (% per bin)');
else, ylabel('PSD ((% BOLD)^2/Hz)'); end
finish(fig,folder,name,[9 6]);
end

function paired(y,q,palette,task,label,folder,name)
fig=canvas();
hold on
x=(1:3)+linspace(-.08,.08,size(y,1))';
plot(x',y','Color',[.85 .85 .85]);
for j=1:3, scatter(x(:,j),y(:,j),9,palette(j,:),'filled'); end
u=prctile(y,[25 50 75],1);
errorbar(1:3,u(2,:),u(2,:)-u(1,:),u(3,:)-u(2,:),'ko','MarkerFaceColor','k');
pairs=[1 2;2 3;1 3];
span=range(y(:));
for j=1:3
    level=max(y(:))+.18*j*span;
    plot(pairs(j,:),[level level],'k-');
    codes=["ns","*","**","***"];
    text(mean(pairs(j,:)),level+.045*span,codes(1+sum(q(j)<[.05 .01 .001])), ...
        'HorizontalAlignment','center');
end
xticks(1:3); xticklabels(["Rest","Model",task]); xlim([.6 3.4]);
ylim([min(y(:))-.1*span max(y(:))+.7*span]);
ylabel(label);
finish(fig,folder,name,[6 6]);
end

function fig=canvas()
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 10 7]);
end

function finish(fig,folder,name,cm)
set(fig,'Position',[1 1 cm]);
set(findall(fig,'Type','axes'),'FontName','Arial','FontSize',8,'Box','off','TickDir','out');
export_panel(fig,fullfile(folder,string(name)+".png"),cm);
close(fig);
end

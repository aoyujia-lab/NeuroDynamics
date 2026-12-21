function hznu_sinusoid(R,dest,doPlot)
% Each eligible scan contributes its own canonical and flexible design.
if ~isfolder(dest), mkdir(dest); end
ph=(0:359)*pi/180;
W=[cos(ph);sin(ph)];
cols={[1 4],1:4};
bins=1+round(2048/58)+(-1:1);
ret=zeros(360,4);
for fixed=0:1
    count=0;
    for run=1:numel(R)
        for i=find(R(run).eligible(:))'
            D=R(run).designs{i};
            on=R(run).onsets_seconds{i};
            n=size(D,1);
            if fixed
                a=floor(on(1))+1;
                pulse=D(a:a+47,1:3);
                D(:,1:3)=0;
                for b=a+58*(0:numel(on)-1)
                    ix=b:min(b+47,n);
                    D(ix,1:3)=pulse(1:numel(ix),:);
                end
            end
            Y=sin(2*pi*(0:n-1)'/58+[0 pi/2]);
            F=fft(Y,2048);
            P=sum(abs(F(bins,:)*W).^2,1);
            for model=1:2
                X=[D(:,cols{model}) linspace(-1,1,n)'];
                e=Y-X*(X\Y);
                F=fft(e-mean(e),2048);
                j=2*fixed+model;
                ret(:,j)=ret(:,j)+100*sum(abs(F(bins,:)*W).^2,1)'./P';
            end
            count=count+1;
        end
    end
    assert(count==120,'Expected 20 participants x 6 runs');
    ix=2*fixed+(1:2);
    ret(:,ix)=ret(:,ix)/count;
end
T=array2table([(0:359)' ret],'VariableNames',{'Phase_deg','HZNU_Canonical_pct','HZNU_Flexible_pct','Fixed58_Canonical_pct','Fixed58_Flexible_pct'});
writetable(T,fullfile(dest,'HZNU_sinusoid.csv'));
if ~doPlot, return; end
S=panel_style();
for k=3:4
 fig=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 4.5 3.45],'PaperUnits','centimeters','PaperPosition',[0 0 4.5 3.45],'PaperSize',[4.5 3.45],'PaperPositionMode','manual','InvertHardcopy','off','Renderer','painters');
 ax=axes(fig,'Position',[.238 .258 .69 .681],'FontName','Arial','FontSize',6.5,'XColor',S.ink,'YColor',S.ink,'TickDir','out','Box','off','LineWidth',.6,'TickLength',[.023 .023]);hold(ax,'on');
 xlim([0 360]);ylim([-3 104]);xticks(0:90:360);yticks(0:25:100);xtickangle(0);
 for yy=[25,50,75,100],plot([0 360],[yy yy],'-','Color',[.90 .91 .92],'LineWidth',.35);end
 for j=1:2
  serie=ret(:,2*k-6+j);
  plot(0:360,[serie;serie(1)],'Color',S.hrf_colors(j,:),'LineWidth',1.1);
 end
 xlabel('Input phase (degrees)','FontName','Arial','FontSize',7,'Color',S.ink);
 print(fig,fullfile(dest,sprintf('dual%d.png',k)),'-dpng','-r600');close(fig);
end

end

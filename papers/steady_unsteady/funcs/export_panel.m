function export_panel(fig,file,size_cm)
% Export one independent plot at its native dimensions.
folder = fileparts(file);
if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
set(fig,'PaperUnits','centimeters','PaperPosition',[0 0 size_cm], ...
    'PaperSize',size_cm,'PaperPositionMode','manual','InvertHardcopy','off');
print(fig,char(file),'-dpng','-r600');
end

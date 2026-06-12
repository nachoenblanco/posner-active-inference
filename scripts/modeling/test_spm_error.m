try
    fit_posner_spm;
catch ME
    disp('GLOBAL ERROR CAUGHT:');
    disp(ME.message);
    for i = 1:length(ME.stack)
        disp([ME.stack(i).file ' - ' ME.stack(i).name ' - line ' num2str(ME.stack(i).line)]);
    end
end

%% AMGFTR demo
addpath(genpath(pwd));
clear
clc
addpath('ClusteringMeasure','Data','tools');
data_names ={'MSRC_v1'};
%参数范围
lam1 = 10^-5;
lam2 = 10^-5;
lam3 = 10;
for each_data = 1:numel(data_names)
    clearvars -except each_data data_names lam1 lam2 lam3;
    dataset =  data_names{each_data};
    fprintf('Dataset: %s\n', dataset);
    load(dataset)  % 文件中存在 X (cell) 与 gt（标签）
    if exist('fea','var')%针对变量为fea的数据集
        X = fea;
    elseif exist('data','var')
        X = data;
    end
    if exist('Y','var')
        gt = Y;
    elseif exist('y','var')
        gt = y;
    elseif exist('labels','var')
        gt = labels;
    end
    %%
    V = numel(X);  % 视图数量
    nClass = length(unique(gt));
    for v = 1:V
        X{v} = NormalizeData(X{v});
    end

    options.lambda1 = lam1;
    options.lambda2 = lam2;
    options.lambda3 = lam3;
    tic;
    [Z,S,obj] = AMGFTR_main(X,options.lambda1,options.lambda2,options.lambda3);
    time = toc;
    options.time = time;
    options.obj = obj;
    
    Aff = zeros(size(Z{1}));
    for v = 1:V
        Aff = Aff + Z{v};
    end
    Aff = Aff / V;
    Aff = (abs(Aff) + abs(Aff)') / 2;
    
    temp1 = zeros(1,20);
    temp2 = zeros(1,20);
    temp3 = zeros(1,20);
    temp4 = zeros(1,20);
    temp5 = zeros(1,20);
    temp6 = zeros(1,20);
    parfor sx = 1:20
        l =  SpectralClustering(Aff, nClass);
        res = bestMap(gt,l);
        acc = sum(res==gt)/length(gt);
        nmi = MutualInfo(gt,res);
        ari = RandIndex(gt, res);
        [f,p,r] = compute_f(gt,l);
        temp1(sx) = acc;
        temp2(sx) = nmi;
        temp3(sx) = ari;
        temp4(sx) = f;
        temp5(sx) = p;
        temp6(sx) = r;
    end
    
    % 记录结果
    model.average_acc = mean(temp1);
    model.std_acc = std(temp1);
    model.average_NMI = mean(temp2);
    model.std_NMI = std(temp2);
    model.average_ARI = mean(temp3); % 添加 ARI 的均值
    model.std_ARI = std(temp3);     % 添加 ARI 的标准差
    model.average_fscore = mean(temp4);
    model.std_fscore = std(temp4);
    model.average_precision = mean(temp5);
    model.std_precision = std(temp5);
    model.average_recall = mean(temp6);
    model.std_recall = std(temp6);
    model.opts = options;
    
    
    % 保存
    outPath = fullfile('AMGFTR_results',dataset,['lambda1-' num2str(options.lambda1)],['lambda2-' num2str(options.lambda2)],['lambda3-' num2str(options.lambda3)]);
    if ~exist(outPath, 'dir')
        mkdir(outPath);
    end
    file_name = 'model.mat';
    save(fullfile(outPath, file_name), 'model');
    
   % 显示结果
    fprintf('ACC=%.4f  NMI=%.4f  ARI=%.4f\n', model.average_acc, model.average_NMI, model.average_ARI);
    fprintf('F=%.4f  Precision=%.4f  Recall=%.4f\n', model.average_fscore, model.average_precision, model.average_recall);
end
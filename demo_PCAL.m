%%
clear;
clc;
addpath(genpath('./tools/'));

dsPath = './Dataset/';
resPath = './Results/';

%% Load data
dataName = 'Caltech101-20';
disp(dataName);

load(fullfile(dsPath, [dataName '.mat']), 'X', 'Y');

if ~exist(resPath, 'dir')
    mkdir(resPath);
end

nView = length(X);

for i = 1:nView
    X{i} = double(X{i}');
end

gt = double(Y(:));
K = length(unique(gt));

%% Parameters
m = 3*K;
alpha = 1e4;
beta = 1e4;
lambda = 10;

seeds = 11:20;

nRun = length(seeds);
resall = zeros(nRun, 8);
timer = zeros(nRun, 1);
objall = cell(nRun, 1);

%% Clustering
for i = 1:nRun

    tic;

    [F, Obj] = PCAL(X, K, m, alpha, beta, lambda, seeds(i));

    [~, idx] = max(F, [], 1);

    timer(i) = toc;

    res = Clustering8Measure(gt, idx);

    resall(i, :) = res(:)';
    objall{i} = Obj;

    fprintf(['Run: %d, ACC: %.4f, NMI: %.4f, ', ...
        'Purity: %.4f, F-score: %.4f, Time: %.4f s\n'], ...
        i, res(1), res(2), res(3), res(4), timer(i));

end

%% Results
meanRes = mean(resall, 1);
stdRes = std(resall, 0, 1);

if nRun > 1

    fprintf('\nACC: %.4f +/- %.4f\n', ...
        meanRes(1), stdRes(1));

    fprintf('NMI: %.4f +/- %.4f\n', ...
        meanRes(2), stdRes(2));

    fprintf('Purity: %.4f +/- %.4f\n', ...
        meanRes(3), stdRes(3));

    fprintf('F-score: %.4f +/- %.4f\n', ...
        meanRes(4), stdRes(4));

    fprintf('Time: %.4f s\n', mean(timer));

end

save(fullfile(resPath, [dataName '_PCAL.mat']), ...
    'resall', 'meanRes', 'stdRes', 'timer', 'objall', ...
    'm', 'alpha', 'beta', 'lambda', 'seeds');
%% ========================================================================
%  DC MOTOR - IDŐINDEXELT PINN (1-4. FÁZIS) BENCHMARK FUTTATÓ SCRIPT
%  ========================================================================
%  Ez a script a 4 alap (t -> x(t) típusú) DC motor PINN megvalósítást
%  futtatja le egymás után, egységesen kiértékelve és elmentve őket:
%    1. fázis: Forward lépcsőválasz (DCmotor_modelLoss)
%    2. fázis: Inverz paraméterbecslés (J, b) adatritkítással (DCmotor_modelLoss_learnParam)
%    3. fázis: Változó kapocsfeszültség (DCmotor_modelLoss_ChangingVoltage)
%    4. fázis: Ismeretlen dinamikus terhelés (DCmotor_modelLoss_DynamicLoad)
%
%  HASZNÁLAT:
%    1) Lent az "1. BEÁLLÍTÁSOK" részben kapcsold be/ki (true/false), hogy
%       melyik fázisokat akarod újrafuttatni.
%    2) Az eredmények a 'benchmark_results_basic' mappába kerülnek (.mat + .csv).
%  ========================================================================

clear;
clc;
close all;

%% 1. BEÁLLÍTÁSOK (ITT TUDOD EGYSZERŰEN ÁLLÍTANI A MÉRÉSEKET)

randomSeed   = 42;
outputFolder = "benchmark_results_basic";

% --- 1. FÁZIS: Forward állandó feszültség (12 V lépcső) ---
cfgStage1.enabled           = true;
cfgStage1.dataPoints        = 50;
cfgStage1.numCollocation    = 50;
cfgStage1.lambdaPhysics     = 1;
cfgStage1.lambdaData        = 1;
cfgStage1.numAdamIterations = 20000;
cfgStage1.learningRate      = 1e-3;

% --- 2. FÁZIS: Inverz paraméterbecslés (J, b) + adatritkítási sorozat ---
cfgStage2.enabled           = true;
cfgStage2.dataPointsList    = [50, 25, 13, 5, 3, 1]; % Minden elemre külön futás!
cfgStage2.numCollocation    = 50;
cfgStage2.J_init            = 0.01;
cfgStage2.b_init            = 0.10;
cfgStage2.lambdaPhysics     = 1;
cfgStage2.lambdaData        = 1;
cfgStage2.numAdamIterations = 10000;
cfgStage2.learningRate      = 1e-3;

% --- 3. FÁZIS: Változó (lépcsős) feszültség ---
cfgStage3.enabled           = true;
cfgStage3.dataPoints        = 50;
cfgStage3.numCollocation    = 50;
cfgStage3.lambdaPhysics     = 1;
cfgStage3.lambdaData        = 1;
cfgStage3.numAdamIterations = 20000;
cfgStage3.learningRate      = 1e-3;

% --- 4. FÁZIS: Ismeretlen dinamikus terhelés ---
cfgStage4.enabled           = true;
cfgStage4.dataPoints        = 200;
cfgStage4.numCollocation    = 500;
cfgStage4.lambdaPhysics     = 1;
cfgStage4.lambdaData        = 1;
cfgStage4.lambdaLoadChange  = 2e-4;
cfgStage4.numAdamIterations = 10000;
cfgStage4.learningRate      = 1e-3;

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

summaryRows = {};


%% ========================================================================
%  1. FÁZIS: FORWARD LÉPCSŐVÁLASZ (ÁLLANDÓ FESZÜLTSÉG)
%  ========================================================================
if cfgStage1.enabled
    fprintf("=========================================================================\n");
    fprintf("1. FÁZIS: Forward PINN (állandó feszültség)\n");
    fprintf("=========================================================================\n");
    rng(randomSeed);

    odeRef = load("DCmotor_ODE45_reference.mat");
    dataID = round(linspace(1, length(odeRef.t), cfgStage1.dataPoints));
    tData  = dlarray(odeRef.t(dataID)', "CB");
    yData  = dlarray(odeRef.y(dataID, :)', "CB");
    tColl  = dlarray(linspace(0, odeRef.t(end), cfgStage1.numCollocation), "CB");
    y0     = dlarray(odeRef.y(1, :)', "CB");
    t0     = dlarray(odeRef.t(1), "CB");

    net = buildTimeMLP(3);
    avgGrad = []; avgSqGrad = [];
    lossHist = zeros(cfgStage1.numAdamIterations, 1);

    tStart = tic;
    for iter = 1:cfgStage1.numAdamIterations
        [loss, grad] = dlfeval(@DCmotor_modelLoss, net, tColl, t0, tData, yData, ...
            odeRef.R, odeRef.L, odeRef.J, odeRef.b, odeRef.Kt, odeRef.Ke, ...
            odeRef.U0, odeRef.load_torque, y0, cfgStage1.lambdaPhysics, cfgStage1.lambdaData);
        [net, avgGrad, avgSqGrad] = adamupdate(net, grad, avgGrad, avgSqGrad, iter, cfgStage1.learningRate);
        lossHist(iter) = extractdata(loss);
        if mod(iter, 5000) == 0 || iter == 1
            fprintf("  Iter %5d | Loss: %.5g\n", iter, lossHist(iter));
        end
    end
    trainTime = toc(tStart);

    yPINN = extractdata(predict(net, dlarray(odeRef.t', "CB")))';
    rmse  = sqrt(mean((yPINN - odeRef.y).^2, 1));
    fprintf("  Kész (%.2f s) | RMSE i: %.5g A | w: %.5g rad/s | theta: %.5g rad\n\n", ...
        trainTime, rmse(1), rmse(2), rmse(3));

    result = struct('stage', "stage1_forward", 'config', cfgStage1, 't', odeRef.t, ...
        'yRef', odeRef.y, 'yPINN', yPINN, 'rmse', rmse, 'lossHist', lossHist, 'trainTime', trainTime);
    save(fullfile(outputFolder, "stage1_forward.mat"), "result");

    summaryRows(end+1, :) = {'stage1_forward', cfgStage1.dataPoints, rmse(1), rmse(2), rmse(3), NaN, NaN, NaN, trainTime}; %#ok<SAGROW>
end


%% ========================================================================
%  2. FÁZIS: INVERZ PARAMÉTERBECSLÉS (J, b) ÉS ADATRITKÍTÁSI VIZSGÁLAT
%  ========================================================================
if cfgStage2.enabled
    fprintf("=========================================================================\n");
    fprintf("2. FÁZIS: Inverz paraméterbecslés (J, b) - adatritkítási sorozat\n");
    fprintf("=========================================================================\n");

    odeRef = load("DCmotor_ODE45_reference.mat");
    tColl  = dlarray(linspace(0, odeRef.t(end), cfgStage2.numCollocation), "CB");
    y0     = dlarray(odeRef.y(1, :)', "CB");
    t0     = dlarray(odeRef.t(1), "CB");

    for idx = 1:numel(cfgStage2.dataPointsList)
        Nd = cfgStage2.dataPointsList(idx);
        fprintf("  --- N_d = %d adatpont ---\n", Nd);
        rng(randomSeed);

        dataID = round(linspace(1, length(odeRef.t), Nd));
        tData  = dlarray(odeRef.t(dataID)', "CB");
        yData  = dlarray(odeRef.y(dataID, :)', "CB");

        net   = buildTimeMLP(3);
        J_est = dlarray(cfgStage2.J_init);
        b_est = dlarray(cfgStage2.b_init);

        avgGrad = []; avgSqGrad = [];
        avgGradJ = []; avgSqGradJ = [];
        avgGradb = []; avgSqGradb = [];
        lossHist = zeros(cfgStage2.numAdamIterations, 1);
        J_hist   = zeros(cfgStage2.numAdamIterations, 1);
        b_hist   = zeros(cfgStage2.numAdamIterations, 1);

        tStart = tic;
        for iter = 1:cfgStage2.numAdamIterations
            [loss, grad, ~, ~, ~, gradJ, gradb] = dlfeval( ...
                @DCmotor_modelLoss_learnParam, net, tColl, t0, tData, yData, ...
                odeRef.R, odeRef.L, J_est, b_est, odeRef.Kt, odeRef.Ke, ...
                odeRef.U0, odeRef.load_torque, y0, cfgStage2.lambdaPhysics, cfgStage2.lambdaData);

            [net, avgGrad, avgSqGrad]       = adamupdate(net, grad, avgGrad, avgSqGrad, iter, cfgStage2.learningRate);
            [J_est, avgGradJ, avgSqGradJ]   = adamupdate(J_est, gradJ, avgGradJ, avgSqGradJ, iter, cfgStage2.learningRate);
            [b_est, avgGradb, avgSqGradb]   = adamupdate(b_est, gradb, avgGradb, avgSqGradb, iter, cfgStage2.learningRate);

            lossHist(iter) = extractdata(loss);
            J_hist(iter)   = extractdata(J_est);
            b_hist(iter)   = extractdata(b_est);
        end
        trainTime = toc(tStart);

        J_final = double(extractdata(J_est));
        b_final = double(extractdata(b_est));
        J_errPct = 100 * abs(J_final - odeRef.J) / odeRef.J;
        b_errPct = 100 * abs(b_final - odeRef.b) / odeRef.b;

        yPINN = extractdata(predict(net, dlarray(odeRef.t', "CB")))';
        rmse  = sqrt(mean((yPINN - odeRef.y).^2, 1));

        fprintf("  Kész (%.2f s) | J = %.5f (%.2f%% hiba) | b = %.5f (%.2f%% hiba) | i RMSE: %.4g A\n", ...
            trainTime, J_final, J_errPct, b_final, b_errPct, rmse(1));

        result = struct('stage', sprintf("stage2_learnParam_Nd%d", Nd), 'Nd', Nd, 'config', cfgStage2, ...
            't', odeRef.t, 'yRef', odeRef.y, 'yPINN', yPINN, 'rmse', rmse, ...
            'J_true', odeRef.J, 'b_true', odeRef.b, 'J_est', J_final, 'b_est', b_final, ...
            'J_errPct', J_errPct, 'b_errPct', b_errPct, ...
            'J_hist', J_hist, 'b_hist', b_hist, 'lossHist', lossHist, 'trainTime', trainTime);
        save(fullfile(outputFolder, sprintf("stage2_learnParam_Nd%d.mat", Nd)), "result");

        summaryRows(end+1, :) = {sprintf('stage2_Nd%d', Nd), Nd, rmse(1), rmse(2), rmse(3), NaN, J_errPct, b_errPct, trainTime}; %#ok<SAGROW>
    end
    fprintf("\n");
end


%% ========================================================================
%  3. FÁZIS: VÁLTOZÓ KAPOCSFESZÜLTSÉG
%  ========================================================================
if cfgStage3.enabled
    fprintf("=========================================================================\n");
    fprintf("3. FÁZIS: Változó kapocsfeszültség PINN\n");
    fprintf("=========================================================================\n");
    rng(randomSeed);

    odeRef = load("DCmotor_ODE45_reference_ChangingVoltage.mat");
    dataID = round(linspace(1, length(odeRef.t), cfgStage3.dataPoints));
    tData  = dlarray(odeRef.t(dataID)', "CB");
    yData  = dlarray(odeRef.y(dataID, :)', "CB");
    tColl  = dlarray(linspace(0, odeRef.t(end), cfgStage3.numCollocation), "CB");
    UColl  = dlarray(odeRef.U(tColl), "CB");
    y0     = dlarray(odeRef.y(1, :)', "CB");
    t0     = dlarray(odeRef.t(1), "CB");

    net = buildTimeMLP(3);
    avgGrad = []; avgSqGrad = [];
    lossHist = zeros(cfgStage3.numAdamIterations, 1);

    tStart = tic;
    for iter = 1:cfgStage3.numAdamIterations
        [loss, grad] = dlfeval(@DCmotor_modelLoss_ChangingVoltage, net, tColl, t0, tData, yData, ...
            odeRef.R, odeRef.L, odeRef.J, odeRef.b, odeRef.Kt, odeRef.Ke, ...
            UColl, odeRef.load_torque, y0, cfgStage3.lambdaPhysics, cfgStage3.lambdaData);
        [net, avgGrad, avgSqGrad] = adamupdate(net, grad, avgGrad, avgSqGrad, iter, cfgStage3.learningRate);
        lossHist(iter) = extractdata(loss);
        if mod(iter, 5000) == 0 || iter == 1
            fprintf("  Iter %5d | Loss: %.5g\n", iter, lossHist(iter));
        end
    end
    trainTime = toc(tStart);

    yPINN = extractdata(predict(net, dlarray(odeRef.t', "CB")))';
    rmse  = sqrt(mean((yPINN - odeRef.y).^2, 1));
    fprintf("  Kész (%.2f s) | RMSE i: %.5g A | w: %.5g rad/s | theta: %.5g rad\n\n", ...
        trainTime, rmse(1), rmse(2), rmse(3));

    result = struct('stage', "stage3_changingVoltage", 'config', cfgStage3, 't', odeRef.t, ...
        'yRef', odeRef.y, 'yPINN', yPINN, 'rmse', rmse, 'lossHist', lossHist, 'trainTime', trainTime);
    save(fullfile(outputFolder, "stage3_changingVoltage.mat"), "result");

    summaryRows(end+1, :) = {'stage3_changingVoltage', cfgStage3.dataPoints, rmse(1), rmse(2), rmse(3), NaN, NaN, NaN, trainTime}; %#ok<SAGROW>
end


%% ========================================================================
%  4. FÁZIS: ISMERETLEN DINAMIKUS TERHELÉS
%  ========================================================================
if cfgStage4.enabled
    fprintf("=========================================================================\n");
    fprintf("4. FÁZIS: Ismeretlen dinamikus terhelés PINN\n");
    fprintf("=========================================================================\n");
    rng(randomSeed);

    odeRef = load("DCmotor_ODE45_reference_DynamicLoad.mat");
    dataID = round(linspace(1, length(odeRef.t), cfgStage4.dataPoints));
    tData  = dlarray(odeRef.t(dataID)', "CB");
    yData  = dlarray(odeRef.y(dataID, 1:2)', "CB");
    tColl  = dlarray(linspace(0, odeRef.t(end), cfgStage4.numCollocation), "CB");
    y0     = dlarray(odeRef.y(1, :)', "CB");
    t0     = dlarray(odeRef.t(1), "CB");

    net = buildTimeMLP(4);
    avgGrad = []; avgSqGrad = [];
    lossHist = zeros(cfgStage4.numAdamIterations, 1);

    tStart = tic;
    for iter = 1:cfgStage4.numAdamIterations
        [loss, grad] = dlfeval(@DCmotor_modelLoss_DynamicLoad, net, tColl, t0, tData, yData, ...
            odeRef.R, odeRef.L, odeRef.J, odeRef.b, odeRef.Kt, odeRef.Ke, ...
            odeRef.U0, y0, cfgStage4.lambdaPhysics, cfgStage4.lambdaData, cfgStage4.lambdaLoadChange);
        [net, avgGrad, avgSqGrad] = adamupdate(net, grad, avgGrad, avgSqGrad, iter, cfgStage4.learningRate);
        lossHist(iter) = extractdata(loss);
        if mod(iter, 2500) == 0 || iter == 1
            fprintf("  Iter %5d | Loss: %.5g\n", iter, lossHist(iter));
        end
    end
    trainTime = toc(tStart);

    yPINN    = extractdata(predict(net, dlarray(odeRef.t', "CB")))';
    rmse     = sqrt(mean((yPINN(:, 1:3) - odeRef.y).^2, 1));
    rmseLoad = sqrt(mean((yPINN(:, 4) - odeRef.load_torque).^2));
    fprintf("  Kész (%.2f s) | RMSE i: %.5g A | w: %.5g rad/s | M_L: %.5g Nm\n\n", ...
        trainTime, rmse(1), rmse(2), rmseLoad);

    result = struct('stage', "stage4_dynamicLoad", 'config', cfgStage4, 't', odeRef.t, ...
        'yRef', odeRef.y, 'loadRef', odeRef.load_torque, 'yPINN', yPINN, ...
        'rmse', rmse, 'rmseLoad', rmseLoad, 'lossHist', lossHist, 'trainTime', trainTime);
    save(fullfile(outputFolder, "stage4_dynamicLoad.mat"), "result");

    summaryRows(end+1, :) = {'stage4_dynamicLoad', cfgStage4.dataPoints, rmse(1), rmse(2), rmse(3), rmseLoad, NaN, NaN, trainTime}; %#ok<SAGROW>
end


%% ÖSSZESÍTŐ MENTÉSE
if ~isempty(summaryRows)
    summaryTable = cell2table(summaryRows, 'VariableNames', { ...
        'Stage', 'DataPoints', 'iRMSE_A', 'wRMSE_rads', 'thetaRMSE_rad', 'LoadRMSE_Nm', ...
        'J_ErrPct', 'b_ErrPct', 'TrainTime_s'});
    disp("=== ALAP DC MOTOR PINN (1-4. FÁZIS) ÖSSZESÍTŐ ===");
    disp(summaryTable);
    save(fullfile(outputFolder, "basic_pinn_summary.mat"), "summaryTable");
    writetable(summaryTable, fullfile(outputFolder, "basic_pinn_summary.csv"));
end

disp("Minden kiválasztott 1-4. fázisú DC motor PINN lefutott!");


%% SEGÉDFÜGGVÉNY
function net = buildTimeMLP(numOutputs)
    layers = [
        featureInputLayer(1)
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(16)
        tanhLayer
        fullyConnectedLayer(numOutputs)
    ];
    net = dlnetwork(layers);
end

%% ========================================================================
%  RUGÓ-TÖMEG-CSILLAPÍTÓ (SPRING-MASS-DAMPER) PINN BENCHMARK FUTTATÓ SCRIPT
%  ========================================================================
%  Ez a script a rugó-tömeg-csillapító rendszer két kísérletsorozatát
%  futtatja le átlátható, könnyen állítható módon:
%    A) Forward probléma - optimalizálók összehasonlítása (Adam, L-BFGS, hibrid)
%    B) Inverz probléma  - paraméterbecslés (c, k) kis és nagy zaj mellett,
%                          különböző lambdaPhysics súlyokkal
%
%  HASZNÁLAT:
%    1) Lent az "1. BEÁLLÍTÁSOK" részben kapcsold be/ki (enabled = true/false)
%       az egyes eseteket (vagy akár az egész Forward / Inverz blokkot).
%    2) Az eredmények a 'PINN_SpringMass/benchmark_results' mappába kerülnek.
%  ========================================================================

clear;
clc;
close all;

scriptPath = fileparts(mfilename("fullpath"));
addpath(scriptPath);
addpath(fullfile(fileparts(scriptPath), "Functions"));

%% 1. BEÁLLÍTÁSOK (ITT TUDOD EGYSZERŰEN ÁLLÍTANI A MÉRÉSEKET)

randomSeed   = 42;
outputFolder = fullfile(scriptPath, "benchmark_results");

% --- Közös fizikai és időtartomány beállítások ---
m                   = 1.0;   % Tömeg [kg]
initialDisplacement = 0.1;   % Kezdeti kitérés [m]
initialVelocity     = 0.0;   % Kezdeti sebesség [m/s]
tMax                = 30.0;  % Szimulációs idő [s]
numCollocation      = 50;    % Kollokációs pontok száma
dataPoints          = 50;    % Zajos mérési pontok száma

% --- A) FORWARD OPTIMALIZÁLÓ ÖSSZEHASONLÍTÁS ---
runForwardBlock = true;
fwdParams = struct('c', 0.25, 'k', 1.0, 'noiseLevel', 0.02, 'lambdaPhysics', 1, 'lambdaData', 1);

% lrSchedule: 4 elemű vektor [1. negyed, 2. negyed, 3. negyed, 4. negyed]
forwardScenarios = [ ...
    struct('enabled', true, 'name', "fwd1_adam_only",         'adamIters', 20000, 'lbfgsIters',   0, 'lrSchedule', [1e-3, 1e-3, 1e-3, 1e-3]), ...
    struct('enabled', true, 'name', "fwd2_adam_lbfgs",        'adamIters', 20000, 'lbfgsIters', 200, 'lrSchedule', [1e-3, 1e-3, 1e-3, 1e-3]), ...
    struct('enabled', true, 'name', "fwd3_partly_adam_lbfgs", 'adamIters',  6000, 'lbfgsIters', 200, 'lrSchedule', [1e-3, 1e-3, 1e-3, 1e-3]), ...
    struct('enabled', true, 'name', "fwd4_lbfgs_only",        'adamIters',     0, 'lbfgsIters', 300, 'lrSchedule', [1e-3, 1e-3, 1e-3, 1e-3]), ...
    struct('enabled', true, 'name', "fwd5_stepped_adam",      'adamIters', 20000, 'lbfgsIters',   0, 'lrSchedule', [1e-2, 3e-3, 1e-3, 3e-4]), ...
    struct('enabled', true, 'name', "fwd6_stepped_adam_lbfgs",'adamIters', 20000, 'lbfgsIters', 100, 'lrSchedule', [1e-2, 3e-3, 1e-3, 3e-4]) ...
];

% --- B) INVERZ PARAMÉTERBECSLÉS (c, k) ÉS LAMBDA SWEEP ---
runInverseBlock = true;
invParams = struct('cTrue', 0.25, 'kTrue', 0.90, 'cInit', 0.10, 'kInit', 0.50, ...
                   'lambdaData', 1, 'lrParam', 1e-3, 'lrSchedule', [1e-2, 1e-3, 1e-3, 1e-3]);

inverseScenarios = [ ...
    struct('enabled', true,  'name', "inv1_low_noise_lp5",   'noiseLevel', 0.002, 'lambdaPhysics',   5, 'adamIters', 50000, 'lbfgsIters', 200), ...
    struct('enabled', true,  'name', "inv2_high_noise_lp5",  'noiseLevel', 0.020, 'lambdaPhysics',   5, 'adamIters', 50000, 'lbfgsIters', 200), ...
    struct('enabled', true,  'name', "inv3_high_noise_lp10", 'noiseLevel', 0.020, 'lambdaPhysics',  10, 'adamIters', 50000, 'lbfgsIters', 200), ...
    struct('enabled', true,  'name', "inv4_high_noise_lp25", 'noiseLevel', 0.020, 'lambdaPhysics',  25, 'adamIters', 50000, 'lbfgsIters', 200), ...
    struct('enabled', true,  'name', "inv5_high_noise_lp50", 'noiseLevel', 0.020, 'lambdaPhysics',  50, 'adamIters', 50000, 'lbfgsIters', 200), ...
    struct('enabled', false, 'name', "inv6_high_noise_lp100",'noiseLevel', 0.020, 'lambdaPhysics', 100, 'adamIters', 50000, 'lbfgsIters', 200) ...
];

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

tColl = dlarray(linspace(0, tMax, numCollocation), "CB");
t0    = dlarray(0, "CB");
tTest = linspace(0, tMax, 1000);
tTestDL = dlarray(tTest, "CB");


%% ========================================================================
%  A) FORWARD OPTIMALIZÁLÓ ÖSSZEHASONLÍTÁS FUTTATÁSA
%  ========================================================================
if runForwardBlock
    enabledIdx = find([forwardScenarios.enabled]);
    fprintf("=========================================================================\n");
    fprintf("A) SPRING-MASS FORWARD BENCHMARK (%d engedélyezett futás)\n", numel(enabledIdx));
    fprintf("=========================================================================\n");

    odeFcnFwd = @(t, x) [x(2); -(fwdParams.c/m)*x(2) - (fwdParams.k/m)*x(1)];
    [tODE, xODE] = ode45(odeFcnFwd, tTest, [initialDisplacement, initialVelocity]);
    xRefTest = xODE(:, 1)';

    fwdSummary = {};
    for idx = 1:numel(enabledIdx)
        sc = forwardScenarios(enabledIdx(idx));
        fprintf("  [%d/%d] %s (Adam: %d, L-BFGS: %d)...\n", idx, numel(enabledIdx), sc.name, sc.adamIters, sc.lbfgsIters);

        rng(randomSeed);
        [xData, tData] = noisyDataGenerator(tMax, dataPoints, fwdParams.noiseLevel, ...
            m, fwdParams.c, fwdParams.k, initialDisplacement, initialVelocity);

        % 1-25-25-25-25-25-1 hálózat
        net = dlnetwork([
            featureInputLayer(1)
            fullyConnectedLayer(25); tanhLayer
            fullyConnectedLayer(25); tanhLayer
            fullyConnectedLayer(25); tanhLayer
            fullyConnectedLayer(25); tanhLayer
            fullyConnectedLayer(25); tanhLayer
            fullyConnectedLayer(1)
        ]);

        trailingAvg = []; trailingAvgSq = [];
        lossHistAdam  = zeros(sc.adamIters, 1);
        lossHistLBFGS = zeros(sc.lbfgsIters, 1);

        tStart = tic;
        for iter = 1:sc.adamIters
            lr = pickSteppedLR(iter, sc.adamIters, sc.lrSchedule);
            [loss, grad] = dlfeval(@modelLoss, net, tColl, t0, tData, xData, ...
                m, fwdParams.c, fwdParams.k, initialDisplacement, initialVelocity, ...
                fwdParams.lambdaPhysics, fwdParams.lambdaData);
            [net, trailingAvg, trailingAvgSq] = adamupdate(net, grad, trailingAvg, trailingAvgSq, iter, lr);
            lossHistAdam(iter) = extractdata(loss);
        end

        if sc.lbfgsIters > 0
            st = lbfgsState(HistorySize = 20);
            lossFcn = @(n) dlfeval(@modelLoss, n, tColl, t0, tData, xData, ...
                m, fwdParams.c, fwdParams.k, initialDisplacement, initialVelocity, ...
                fwdParams.lambdaPhysics, fwdParams.lambdaData);
            for iter = 1:sc.lbfgsIters
                [net, st] = lbfgsupdate(net, lossFcn, st);
                [loss, ~] = lossFcn(net);
                lossHistLBFGS(iter) = extractdata(loss);
            end
        end
        trainTime = toc(tStart);

        lossHistory = [lossHistAdam; lossHistLBFGS];
        xPINN = double(extractdata(predict(net, tTestDL)));
        rmseX = sqrt(mean((xPINN - xRefTest).^2));
        finalLoss = lossHistory(end);

        fprintf("    Kész (%.2f s) | Final Loss: %.4e | x RMSE: %.4e m\n", trainTime, finalLoss, rmseX);

        result = struct('scenario', sc, 'params', fwdParams, 'tData', extractdata(tData), ...
            'xData', extractdata(xData), 'tTest', tTest, 'xRef', xRefTest, 'xPINN', xPINN, ...
            'lossHistAdam', lossHistAdam, 'lossHistLBFGS', lossHistLBFGS, ...
            'finalLoss', finalLoss, 'rmseX', rmseX, 'trainTime', trainTime);
        save(fullfile(outputFolder, sc.name + ".mat"), "result");

        fwdSummary(end+1, :) = {char(sc.name), sc.adamIters, sc.lbfgsIters, trainTime, finalLoss, rmseX}; %#ok<SAGROW>
    end

    if ~isempty(fwdSummary)
        fwdTable = cell2table(fwdSummary, 'VariableNames', {'Scenario', 'AdamIters', 'LBFGSIters', 'Time_s', 'FinalLoss', 'xRMSE_m'});
        disp("=== SPRING-MASS FORWARD ÖSSZESÍTŐ ===");
        disp(fwdTable);
        save(fullfile(outputFolder, "springmass_forward_summary.mat"), "fwdTable");
        writetable(fwdTable, fullfile(outputFolder, "springmass_forward_summary.csv"));
    end
end


%% ========================================================================
%  B) INVERZ PARAMÉTERBECSLÉS (c, k) FUTTATÁSA
%  ========================================================================
if runInverseBlock
    enabledIdx = find([inverseScenarios.enabled]);
    fprintf("\n=========================================================================\n");
    fprintf("B) SPRING-MASS INVERZ BENCHMARK (%d engedélyezett futás)\n", numel(enabledIdx));
    fprintf("=========================================================================\n");

    odeFcnInv = @(t, x) [x(2); -(invParams.cTrue/m)*x(2) - (invParams.kTrue/m)*x(1)];
    [~, xODE] = ode45(odeFcnInv, tTest, [initialDisplacement, initialVelocity]);
    xRefTest  = xODE(:, 1)';

    invSummary = {};
    for idx = 1:numel(enabledIdx)
        sc = inverseScenarios(enabledIdx(idx));
        fprintf("  [%d/%d] %s (sigma = %.4f, lambdaPhys = %g)...\n", ...
            idx, numel(enabledIdx), sc.name, sc.noiseLevel, sc.lambdaPhysics);

        rng(randomSeed);
        [xData, tData] = noisyDataGenerator(tMax, dataPoints, sc.noiseLevel, ...
            m, invParams.cTrue, invParams.kTrue, initialDisplacement, initialVelocity);

        % 1-8-32-32-16-16-1 hálózat
        net = dlnetwork([
            featureInputLayer(1)
            fullyConnectedLayer(8);  tanhLayer
            fullyConnectedLayer(32); tanhLayer
            fullyConnectedLayer(32); tanhLayer
            fullyConnectedLayer(16); tanhLayer
            fullyConnectedLayer(16); tanhLayer
            fullyConnectedLayer(1)
        ]);

        cEst = dlarray(invParams.cInit);
        kEst = dlarray(invParams.kInit);
        trailingAvg = []; trailingAvgSq = [];
        avgC = []; avgSqC = []; avgK = []; avgSqK = [];

        lossHistAdam  = zeros(sc.adamIters, 1);
        lossHistLBFGS = zeros(sc.lbfgsIters, 1);
        cHistAdam     = zeros(sc.adamIters, 1);
        kHistAdam     = zeros(sc.adamIters, 1);

        tStart = tic;
        for iter = 1:sc.adamIters
            lr = pickSteppedLR(iter, sc.adamIters, invParams.lrSchedule);
            [loss, grad, ~, ~, ~, gradC, gradK] = dlfeval( ...
                @modelLoss_LearnableParameters, net, tColl, t0, tData, xData, ...
                m, cEst, kEst, initialDisplacement, initialVelocity, sc.lambdaPhysics, invParams.lambdaData);

            [net, trailingAvg, trailingAvgSq] = adamupdate(net, grad, trailingAvg, trailingAvgSq, iter, lr);
            [cEst, avgC, avgSqC]              = adamupdate(cEst, gradC, avgC, avgSqC, iter, invParams.lrParam);
            [kEst, avgK, avgSqK]              = adamupdate(kEst, gradK, avgK, avgSqK, iter, invParams.lrParam);

            lossHistAdam(iter) = extractdata(loss);
            cHistAdam(iter)    = extractdata(cEst);
            kHistAdam(iter)    = extractdata(kEst);
        end

        if sc.lbfgsIters > 0
            st = lbfgsState(HistorySize = 20);
            lossFcn = @(n) dlfeval(@modelLoss_LearnableParameters, n, tColl, t0, tData, xData, ...
                m, cEst, kEst, initialDisplacement, initialVelocity, sc.lambdaPhysics, invParams.lambdaData);
            for iter = 1:sc.lbfgsIters
                [net, st] = lbfgsupdate(net, lossFcn, st);
                [loss, ~] = lossFcn(net);
                lossHistLBFGS(iter) = extractdata(loss);
            end
        end
        trainTime = toc(tStart);

        cFinal   = double(extractdata(cEst));
        kFinal   = double(extractdata(kEst));
        cErrPct  = 100 * abs(cFinal - invParams.cTrue) / invParams.cTrue;
        kErrPct  = 100 * abs(kFinal - invParams.kTrue) / invParams.kTrue;
        xPINN    = double(extractdata(predict(net, tTestDL)));
        rmseX    = sqrt(mean((xPINN - xRefTest).^2));

        fprintf("    Kész (%.2f s) | c = %.4f (%.2f%%) | k = %.4f (%.2f%%) | x RMSE: %.4e m\n", ...
            trainTime, cFinal, cErrPct, kFinal, kErrPct, rmseX);

        result = struct('scenario', sc, 'params', invParams, 'tData', extractdata(tData), ...
            'xData', extractdata(xData), 'tTest', tTest, 'xRef', xRefTest, 'xPINN', xPINN, ...
            'cEst', cFinal, 'kEst', kFinal, 'cErrPct', cErrPct, 'kErrPct', kErrPct, ...
            'cHistAdam', cHistAdam, 'kHistAdam', kHistAdam, ...
            'lossHistAdam', lossHistAdam, 'lossHistLBFGS', lossHistLBFGS, ...
            'rmseX', rmseX, 'trainTime', trainTime);
        save(fullfile(outputFolder, sc.name + ".mat"), "result");

        invSummary(end+1, :) = {char(sc.name), sc.noiseLevel, sc.lambdaPhysics, cFinal, cErrPct, kFinal, kErrPct, rmseX, trainTime}; %#ok<SAGROW>
    end

    if ~isempty(invSummary)
        invTable = cell2table(invSummary, 'VariableNames', { ...
            'Scenario', 'NoiseSigma', 'LambdaPhysics', 'cEst', 'cErrPct', 'kEst', 'kErrPct', 'xRMSE_m', 'TrainTime_s'});
        disp("=== SPRING-MASS INVERZ ÖSSZESÍTŐ ===");
        disp(invTable);
        save(fullfile(outputFolder, "springmass_inverse_summary.mat"), "invTable");
        writetable(invTable, fullfile(outputFolder, "springmass_inverse_summary.csv"));
    end
end

disp("Minden kiválasztott Spring-Mass benchmark lefutott!");


%% SEGÉDFÜGGVÉNY
function lr = pickSteppedLR(iter, totalIters, lrSchedule)
    if iter <= totalIters / 4
        lr = lrSchedule(1);
    elseif iter <= totalIters / 2
        lr = lrSchedule(2);
    elseif iter <= 3 * totalIters / 4
        lr = lrSchedule(3);
    else
        lr = lrSchedule(4);
    end
end

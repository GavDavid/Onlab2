%% ========================================================================
%  EXPORT RAW FULL-RESOLUTION PLOT DATA FOR LATEX / PGFPLOTS
%  ========================================================================
%  Reads exclusively the final reproducible benchmark .mat files and writes
%  un-downsampled tab-separated .dat files into Documentation/plot_data/.
%  Every single time-series sample and iteration point is preserved verbatim.
%  ========================================================================

clear; clc;

repoRoot = fileparts(fileparts(mfilename("fullpath")));
outDir   = fullfile(repoRoot, "Documentation", "plot_data");
if ~isfolder(outDir)
    mkdir(outDir);
end

fprintf("Exporting full-resolution .dat files to: %s\n", outDir);

%% 1. SPRING-MASS-DAMPER: FORWARD BENCHMARKS (fwd1..fwd6)
smDir = fullfile(repoRoot, "PINN_SpringMass", "benchmark_results");

fwdNames = { ...
    'fwd1_adam_only', ...
    'fwd2_adam_lbfgs', ...
    'fwd3_partly_adam_lbfgs', ...
    'fwd4_lbfgs_only', ...
    'fwd5_stepped_adam', ...
    'fwd6_stepped_adam_lbfgs' ...
};

% Predictions on full 1000-point grid + 50 noisy measurements
fwdPredCols = [];
fwdPredHeaders = {'t', 'xRef'};
for k = 1:numel(fwdNames)
    r = load(fullfile(smDir, [fwdNames{k} '.mat'])).result;
    if k == 1
        fwdPredCols = [r.tTest(:), r.xRef(:)];
        writeTSV(fullfile(outDir, "sm_fwd_meas.dat"), {'tData', 'xData'}, [r.tData(:), r.xData(:)]);
    end
    fwdPredCols = [fwdPredCols, r.xPINN(:)]; %#ok<AGROW>
    fwdPredHeaders{end+1} = fwdNames{k}; %#ok<SAGROW>

    % Full-resolution Adam and L-BFGS loss histories (zero downsampling)
    if ~isempty(r.lossHistAdam)
        itA = (1:numel(r.lossHistAdam))';
        writeTSV(fullfile(outDir, sprintf("sm_%s_loss_adam.dat", fwdNames{k})), ...
            {'iter', 'loss'}, [itA, r.lossHistAdam(:)]);
    end
    if ~isempty(r.lossHistLBFGS)
        itL = (1:numel(r.lossHistLBFGS))';
        writeTSV(fullfile(outDir, sprintf("sm_%s_loss_lbfgs.dat", fwdNames{k})), ...
            {'iter', 'loss'}, [itL, r.lossHistLBFGS(:)]);
    end
end
writeTSV(fullfile(outDir, "sm_fwd_pred.dat"), fwdPredHeaders, fwdPredCols);

%% 2. SPRING-MASS-DAMPER: INVERSE BENCHMARKS (inv1..inv5)
invNames = { ...
    'inv1_low_noise_lp5', ...
    'inv2_high_noise_lp5', ...
    'inv3_high_noise_lp10', ...
    'inv4_high_noise_lp25', ...
    'inv5_high_noise_lp50' ...
};

invSweepRows = zeros(numel(invNames), 7);
invHighPredCols = [];
invHighPredHeaders = {'t', 'xRef'};

for k = 1:numel(invNames)
    r = load(fullfile(smDir, [invNames{k} '.mat'])).result;
    invSweepRows(k, :) = [r.scenario.noiseLevel, r.scenario.lambdaPhysics, ...
        r.cEst, r.cErrPct, r.kEst, r.kErrPct, r.rmseX];

    if k == 1
        % Low-noise displacement prediction, noisy measurements, and full 50k parameter trajectories
        writeTSV(fullfile(outDir, "sm_inv1_pred.dat"), {'t', 'xRef', 'xPINN'}, ...
            [r.tTest(:), r.xRef(:), r.xPINN(:)]);
        writeTSV(fullfile(outDir, "sm_inv1_meas.dat"), {'tData', 'xData'}, ...
            [r.tData(:), r.xData(:)]);
        it = (1:numel(r.cHistAdam))';
        writeTSV(fullfile(outDir, "sm_inv1_param_hist.dat"), {'iter', 'cEst', 'kEst'}, ...
            [it, r.cHistAdam(:), r.kHistAdam(:)]);
    else
        if isempty(invHighPredCols)
            invHighPredCols = [r.tTest(:), r.xRef(:)];
            writeTSV(fullfile(outDir, "sm_inv_high_meas.dat"), {'tData', 'xData'}, ...
                [r.tData(:), r.xData(:)]);
        end
        invHighPredCols = [invHighPredCols, r.xPINN(:)]; %#ok<AGROW>
        invHighPredHeaders{end+1} = invNames{k}; %#ok<SAGROW>
    end
end
writeTSV(fullfile(outDir, "sm_inv_high_pred.dat"), invHighPredHeaders, invHighPredCols);
writeTSV(fullfile(outDir, "sm_inv_high_sweep.dat"), ...
    {'sigma', 'lambdaPhys', 'cEst', 'cErrPct', 'kEst', 'kErrPct', 'xRMSE'}, invSweepRows(2:end, :));

%% 3. DC MOTOR: TIME-INDEXED PINN (STAGE 1 - 4)
basicDir = fullfile(repoRoot, "benchmark_results_basic");

% Stage 1: Constant-voltage forward (1000 pts + 50 training points)
s1 = load(fullfile(basicDir, "stage1_forward.mat")).result;
writeTSV(fullfile(outDir, "dc_stage1.dat"), ...
    {'t', 'iRef', 'wRef', 'thRef', 'iPINN', 'wPINN', 'thPINN'}, ...
    [s1.t(:), s1.yRef(:,1), s1.yRef(:,2), s1.yRef(:,3), s1.yPINN(:,1), s1.yPINN(:,2), s1.yPINN(:,3)]);
idx1 = round(linspace(1, numel(s1.t), s1.config.dataPoints));
writeTSV(fullfile(outDir, "dc_stage1_meas.dat"), ...
    {'t', 'iRef', 'wRef', 'thRef'}, ...
    [s1.t(idx1), s1.yRef(idx1,1), s1.yRef(idx1,2), s1.yRef(idx1,3)]);

% Stage 2: Data sparsity sweep (Nd = 50, 25, 13, 5, 3, 1)
ndList = [50, 25, 13, 5, 3, 1];
s2Rows = zeros(numel(ndList), 9);
for k = 1:numel(ndList)
    r = load(fullfile(basicDir, sprintf("stage2_learnParam_Nd%d.mat", ndList(k)))).result;
    s2Rows(k, :) = [k, r.Nd, r.rmse(1), r.rmse(2), r.rmse(3), r.J_est, r.J_errPct, r.b_est, r.b_errPct];
end
writeTSV(fullfile(outDir, "dc_stage2_sparsity.dat"), ...
    {'idx', 'Nd', 'iRMSE', 'wRMSE', 'thRMSE', 'J_est', 'J_errPct', 'b_est', 'b_errPct'}, s2Rows);

% Stage 3: Changing voltage (1000 pts + U(t) + 50 training points)
s3 = load(fullfile(basicDir, "stage3_changingVoltage.mat")).result;
ref3 = load(fullfile(repoRoot, "DCmotor", "DCmotor_ODE45_reference_ChangingVoltage.mat"));
U3 = ref3.U(s3.t);
writeTSV(fullfile(outDir, "dc_stage3.dat"), ...
    {'t', 'U', 'iRef', 'wRef', 'thRef', 'iPINN', 'wPINN', 'thPINN'}, ...
    [s3.t(:), U3(:), s3.yRef(:,1), s3.yRef(:,2), s3.yRef(:,3), s3.yPINN(:,1), s3.yPINN(:,2), s3.yPINN(:,3)]);
idx3 = round(linspace(1, numel(s3.t), s3.config.dataPoints));
writeTSV(fullfile(outDir, "dc_stage3_meas.dat"), ...
    {'t', 'iRef', 'wRef', 'thRef'}, ...
    [s3.t(idx3), s3.yRef(idx3,1), s3.yRef(idx3,2), s3.yRef(idx3,3)]);

% Stage 4: Dynamic load (1000 pts)
s4 = load(fullfile(basicDir, "stage4_dynamicLoad.mat")).result;
writeTSV(fullfile(outDir, "dc_stage4.dat"), ...
    {'t', 'iRef', 'wRef', 'thRef', 'loadRef', 'iPINN', 'wPINN', 'thPINN', 'loadPINN'}, ...
    [s4.t(:), s4.yRef(:,1), s4.yRef(:,2), s4.yRef(:,3), s4.loadRef(:), ...
     s4.yPINN(:,1), s4.yPINN(:,2), s4.yPINN(:,3), s4.yPINN(:,4)]);

%% 4. DC MOTOR: DELAYED OBSERVER TRAINING PROFILE (20 s, 2001 pts, rng(42), sigma=0.01)
odeDel = load(fullfile(repoRoot, "DCmotor_ODE45_reference_DelayedObserver.mat"));
rng(42);
iMeasTrain = odeDel.y(:, 1) + 0.01 * randn(size(odeDel.y(:, 1)));
wMeasTrain = odeDel.y(:, 2) + 0.01 * randn(size(odeDel.y(:, 2)));
writeTSV(fullfile(outDir, "dc_tdl_train_profile.dat"), ...
    {'t', 'U', 'loadRef', 'iRef', 'wRef', 'iMeas', 'wMeas'}, ...
    [odeDel.t(:), odeDel.U(:), odeDel.load_torque(:), odeDel.y(:,1), odeDel.y(:,2), iMeasTrain(:), wMeasTrain(:)]);

%% 5. DC MOTOR: DELAYED OBSERVER BENCHMARKS (scen1..scen4, all 1001 pts)
benchDir = fullfile(repoRoot, "benchmark_results");
scenNames = { ...
    'scen1_nominal', ...
    'scen2_mismatch_low_to_high', ...
    'scen3_denoising_pinn_only', ...
    'scen4_denoising_pinn_loadEq' ...
};

scenBarFull = zeros(numel(scenNames), 16);
for k = 1:numel(scenNames)
    r = load(fullfile(benchDir, [scenNames{k} '.mat'])).result;
    m = r.metrics;
    writeTSV(fullfile(outDir, sprintf("dc_tdl_%s.dat", scenNames{k})), ...
        {'t', 'U', 'loadRef', 'iRef', 'wRef', 'iMeas', 'wMeas', 'loadRaw', 'loadIIR', 'loadNN', 'loadPINN', ...
         'iNN', 'wNN', 'iPINN', 'wPINN', 'iIIR', 'wIIR'}, ...
        [r.tTest(:), r.UTest(:), r.loadTest(:), r.yTest(:,1), r.yTest(:,2), ...
         r.iMeasTest(:), r.omegaMeasTest(:), r.loadEqTest(:), r.loadEqFiltTest(:), ...
         r.yNNTest(:,3), r.yPINNTest(:,3), ...
         r.yNNTest(:,1), r.yNNTest(:,2), r.yPINNTest(:,1), r.yPINNTest(:,2), ...
         r.iSmoothTest(:), r.omegaSmoothTest(:)]);

    scenBarFull(k, :) = [k, ...
        m.load_raw(1), m.load_iir(1), m.load_nn(1), m.load_pinn(1), ...
        m.load_iir(3), m.load_nn(3), m.load_pinn(3), ...
        m.state_raw(1), m.state_iir(1), m.state_nn(1), m.state_pinn(1), ...
        m.state_raw(2), m.state_iir(2), m.state_nn(2), m.state_pinn(2)];
end
writeTSV(fullfile(outDir, "dc_tdl_scen_summary.dat"), ...
    {'idx', 'loadAllRaw', 'loadAllIIR', 'loadAllNN', 'loadAllPINN', ...
     'loadStepIIR', 'loadStepNN', 'loadStepPINN', ...
     'iRaw', 'iIIR', 'iNN', 'iPINN', ...
     'wRaw', 'wIIR', 'wNN', 'wPINN'}, scenBarFull);

%% 6. DC MOTOR: DELAYED OBSERVER LAMBDA_PHYS SWEEP
sw = load(fullfile(repoRoot, "DCmotor_Sweep_Lambda_DelayedObserver_results.mat"));
nSw = numel(sw.lambdaPhysicsList);
swIdx = (1:nSw)';
weightedRatio = (sw.lambdaPhysicsList(:) .* sw.finalPhysArr(:)) ./ max(sw.lambdaData * sw.finalDataArr(:), eps);
writeTSV(fullfile(outDir, "dc_tdl_lambda_sweep_metrics.dat"), ...
    {'idx', 'lambdaPhys', 'rmseAll', 'rmsePlat', 'rmseStep', 'finalPhys', 'finalData', 'ratio', 'iirAll', 'iirPlat', 'iirStep'}, ...
    [swIdx, sw.lambdaPhysicsList(:), sw.rmseAllArr(:), sw.rmsePlateauArr(:), sw.rmseStepArr(:), ...
     sw.finalPhysArr(:), sw.finalDataArr(:), weightedRatio(:), ...
     repmat(sw.iirAll, nSw, 1), repmat(sw.iirPlateau, nSw, 1), repmat(sw.iirStep, nSw, 1)]);

% Full time-series (1001 pts) for sweep predictions
writeTSV(fullfile(outDir, "dc_tdl_lambda_sweep_ts.dat"), ...
    {'t', 'loadRef', 'loadIIR', 'lp0', 'lp1', 'lp5', 'lp15', 'lp40'}, ...
    [sw.tTest(:), sw.loadTest(:), sw.loadEqFiltTest(:), sw.loadPredAll]);

%% 7. DC MOTOR: NONLINEAR FRICTION BENCHMARKS (nonlin1, nonlin2, all 1001 pts + 200 friction pts)
nonlinDir = fullfile(repoRoot, "benchmark_results_nonlin");
nlNames = {'nonlin1_nominal', 'nonlin2_denoising'};

for k = 1:numel(nlNames)
    r = load(fullfile(nonlinDir, [nlNames{k} '.mat'])).result;
    writeTSV(fullfile(outDir, sprintf("dc_%s_ts.dat", nlNames{k})), ...
        {'t', 'U', 'loadRef', 'iRef', 'wRef', 'iMeas', 'wMeas', 'loadRaw', 'loadIIR', 'loadNN', 'loadPINN', ...
         'iNN', 'wNN', 'iPINN', 'wPINN'}, ...
        [r.tTest(:), r.UTest(:), r.loadTest(:), r.yTest(:,1), r.yTest(:,2), ...
         r.iMeasTest(:), r.omegaMeasTest(:), r.loadEqTest(:), r.loadEqFiltTest(:), ...
         r.yNNTest(:,3), r.yPINNTest(:,3), ...
         r.yNNTest(:,1), r.yNNTest(:,2), r.yPINNTest(:,1), r.yPINNTest(:,2)]);

    writeTSV(fullfile(outDir, sprintf("dc_%s_fric.dat", nlNames{k})), ...
        {'omega', 'fricTrue', 'fricLin', 'fricPINN'}, ...
        [r.omegaGrid(:), r.fricTrueGrid(:), r.fricLinGrid(:), r.fricPINNGrid(:)]);
end

fprintf("Export complete! All .dat files written with zero downsampling.\n");

%% HELPER: Write tab-separated numeric file with header
function writeTSV(filepath, headers, mat)
    fid = fopen(filepath, 'w');
    if fid < 0
        error("Cannot open file for writing: %s", filepath);
    end
    fprintf(fid, "%s\n", strjoin(headers, sprintf('\t')));
    fmt = strjoin(repmat({'%.8g'}, 1, size(mat, 2)), '\t');
    fprintf(fid, [fmt '\n'], mat');
    fclose(fid);
    fprintf("  Wrote %-40s (%d rows x %d cols)\n", getBaseName(filepath), size(mat, 1), size(mat, 2));
end

function name = getBaseName(p)
    [~, f, e] = fileparts(p);
    name = char(strcat(f, e));
end

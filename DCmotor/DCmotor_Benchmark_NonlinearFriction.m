clear;
clc;
clf;
close all;

rng(23);

%% Motor paraméterek és nemlineáris súrlódású referencia szimuláció
R = 2.0;
L = 0.5;
J = 0.02;
Kt = 0.1;
Ke = 0.1;

% Valós (nemlineáris) súrlódás - ezt egyik módszer sem ismeri előre
friction = @(w) 0.08 * tanh(10 * w) + 0.03 * w + 0.05 * w .* abs(w);

tSpan = linspace(0, 12, 1201);
dt = tSpan(2) - tSpan(1);

% Első 3 s: üresjárat (load = 0), utána változó terhelés és feszültség
U_train = @(t) 12 * (t < 1.5) + 3 * (t >= 1.5 & t < 3.0) + 8 * (t >= 3.0 & t < 5.0) + ...
               12 * (t >= 5.0 & t < 7.0) + 6 * (t >= 7.0 & t < 9.0) + 10 * (t >= 9.0 & t < 10.5) + 6 * (t >= 10.5);
load_train = @(t) 0 * (t < 3.0) + 0.10 * (t >= 3.0 & t < 5.5) + 0.18 * (t >= 5.5 & t < 8.0) + ...
                  0.05 * (t >= 8.0 & t < 10.0) + 0.14 * (t >= 10.0 & t < 11.2) + 0 * (t >= 11.2);

eqTrain = @(t, y) [(U_train(t) - R*y(1) - Ke*y(2))/L;
                   (Kt*y(1) - friction(y(2)) - load_train(t))/J;
                   y(2)];

[t, y] = ode45(eqTrain, tSpan, [0; 0; 0]);
U = U_train(t)';
loadRef = load_train(t);

noiseLevel = 0.01;
iMeas = y(:, 1)' + noiseLevel * randn(size(y(:, 1)'));
omegaMeas = y(:, 2)' + noiseLevel * randn(size(y(:, 2)'));

unloadedIdx = (t' < 3.0);


%% Klasszikus lineáris b becslése az üresjárati (t < 3 s) szakaszból
tauFilter = 0.03;
alpha = tauFilter / (tauFilter + dt);
iSmooth = zeros(size(iMeas));
omegaSmooth = zeros(size(omegaMeas));
iSmooth(1) = iMeas(1);
omegaSmooth(1) = omegaMeas(1);
for k = 2:length(t)
    iSmooth(k) = alpha * iSmooth(k-1) + (1 - alpha) * iMeas(k);
    omegaSmooth(k) = alpha * omegaSmooth(k-1) + (1 - alpha) * omegaMeas(k);
end
dOmegaSmooth = (omegaSmooth - [0, omegaSmooth(1:end-1)]) / dt;

calIdx = find(unloadedIdx);
%calIdx = calIdx(5:end);
tauFricMeas = Kt * iSmooth(calIdx) - J * dOmegaSmooth(calIdx);
b_lin = tauFricMeas / omegaSmooth(calIdx);
fprintf('Üresjáratból becsült lineáris súrlódás (b_lin): %.4f Nm*s/rad\n\n', b_lin);

dOmegaMeas = (omegaMeas - [0, omegaMeas(1:end-1)]) / dt;
loadEq = (Kt * iMeas - b_lin * omegaMeas - J * dOmegaMeas)';


%% Bemenetek összeállítása (12 késleltetés, k-adik mérés kihagyva)
xInput = [
    U(1:end);
    [U(1)*ones(1,1), U(1:end-1)];   [U(1)*ones(1,2), U(1:end-2)];   [U(1)*ones(1,3), U(1:end-3)];   [U(1)*ones(1,4), U(1:end-4)];
    [U(1)*ones(1,5), U(1:end-5)];   [U(1)*ones(1,6), U(1:end-6)];   [U(1)*ones(1,7), U(1:end-7)];   [U(1)*ones(1,8), U(1:end-8)];
    [U(1)*ones(1,9), U(1:end-9)];   [U(1)*ones(1,10), U(1:end-10)]; [U(1)*ones(1,11), U(1:end-11)]; [U(1)*ones(1,12), U(1:end-12)];
    [zeros(1,1), iMeas(1:end-1)];   [zeros(1,2), iMeas(1:end-2)];   [zeros(1,3), iMeas(1:end-3)];   [zeros(1,4), iMeas(1:end-4)];
    [zeros(1,5), iMeas(1:end-5)];   [zeros(1,6), iMeas(1:end-6)];   [zeros(1,7), iMeas(1:end-7)];   [zeros(1,8), iMeas(1:end-8)];
    [zeros(1,9), iMeas(1:end-9)];   [zeros(1,10), iMeas(1:end-10)]; [zeros(1,11), iMeas(1:end-11)]; [zeros(1,12), iMeas(1:end-12)];
    [zeros(1,1), omegaMeas(1:end-1)];   [zeros(1,2), omegaMeas(1:end-2)];   [zeros(1,3), omegaMeas(1:end-3)];   [zeros(1,4), omegaMeas(1:end-4)];
    [zeros(1,5), omegaMeas(1:end-5)];   [zeros(1,6), omegaMeas(1:end-6)];   [zeros(1,7), omegaMeas(1:end-7)];   [zeros(1,8), omegaMeas(1:end-8)];
    [zeros(1,9), omegaMeas(1:end-9)];   [zeros(1,10), omegaMeas(1:end-10)]; [zeros(1,11), omegaMeas(1:end-11)]; [zeros(1,12), omegaMeas(1:end-12)]
];

xScale = max(abs(xInput), [], 2);
xInput = dlarray(xInput ./ xScale, "CB");
yData = dlarray([iMeas; omegaMeas], "CB");
uData = dlarray(U, "CB");

yDataNN = dlarray([iMeas; omegaMeas; loadEq'], "CB");
yScaleNN = max(abs(extractdata(yDataNN)), [], 2);


%% Hálózatok létrehozása
layers = [
    featureInputLayer(37)
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(3)
];
netInit = dlnetwork(layers);

fricLayers = [
    featureInputLayer(1)
    fullyConnectedLayer(8)
    tanhLayer
    fullyConnectedLayer(8)
    tanhLayer
    fullyConnectedLayer(1)
];
netFric = dlnetwork(fricLayers);

lambdaPhysics = 1;
lambdaData = 20;
numAdamIterations = 20000;


%% 1. PINN tanítása (súrlódási karakterisztika tanulásával)
netPINN = netInit;
averageGrad = [];
averageSqGrad = [];
avgGradFric = [];
avgSqGradFric = [];

for iter = 1:numAdamIterations
    if iter <= 10000
        learningRate = 1e-3;
    elseif iter <= 15000
        learningRate = 3e-4;
    else
        learningRate = 1e-4;
    end

    [loss, gradNet, gradFric, physicsLoss, dataLoss] = dlfeval(...
        @DCmotor_modelLoss_NonlinearFriction, netPINN, netFric, xInput, yData, unloadedIdx, dt,...
        R, L, J, Kt, Ke, uData,...
        lambdaPhysics, lambdaData);

    [netPINN, averageGrad, averageSqGrad] = adamupdate(netPINN, gradNet, averageGrad, averageSqGrad, iter, learningRate);
    [netFric, avgGradFric, avgSqGradFric] = adamupdate(netFric, gradFric, avgGradFric, avgSqGradFric, iter, learningRate);

    if mod(iter, 2000) == 0 || iter == 1
        disp("PINN Iteration: " + iter + ...
            ", Total Loss: " + extractdata(loss) + ...
            ", Physics Loss: " + extractdata(physicsLoss) + ...
            ", Data Loss: " + extractdata(dataLoss));
    end
end


%% 2. Sima NN tanítása (fizika nélkül, b_lin alapú loadEq-val)
netNN = netInit;
avgGradNN = [];
avgSqGradNN = [];

for iter = 1:numAdamIterations
    if iter <= 10000
        learningRate = 1e-3;
    elseif iter <= 15000
        learningRate = 3e-4;
    else
        learningRate = 1e-4;
    end

    [lossNN, gradNN] = dlfeval(@modelLoss_DataOnlyNN, netNN, xInput, yDataNN, yScaleNN);
    [netNN, avgGradNN, avgSqGradNN] = adamupdate(netNN, gradNN, avgGradNN, avgSqGradNN, iter, learningRate);

    if mod(iter, 2000) == 0 || iter == 1
        disp("Sima NN Iteration: " + iter + ", Data Loss: " + extractdata(lossNN));
    end
end


%% Tesztelés nem látott feszültség- és terhelésprofilon
tTestSpan = linspace(0, 10, 1001);
U_test = @(t) 4 * (t < 3.0) + 11 * (t >= 3.0 & t < 7.0) + 5 * (t >= 7.0);
load_torque_test = @(t) 0 * (t < 1.5) + 0.05 * (t >= 1.5 & t < 4.5) + 0.12 * (t >= 4.5 & t < 8.0) + 0 * (t >= 8.0);

eqTest = @(t, y) [(U_test(t) - R*y(1) - Ke*y(2))/L;
                  (Kt*y(1) - friction(y(2)) - load_torque_test(t))/J;
                  y(2)];

[tTest, yTest] = ode45(eqTest, tTestSpan, [0; 0; 0]);
UTest = U_test(tTest)';
loadTest = load_torque_test(tTest);

iMeasTest = yTest(:, 1)' + noiseLevel * randn(size(yTest(:, 1)'));
omegaMeasTest = yTest(:, 2)' + noiseLevel * randn(size(yTest(:, 2)'));

xInputTest = [
    UTest(1:end);
    [UTest(1)*ones(1,1), UTest(1:end-1)];   [UTest(1)*ones(1,2), UTest(1:end-2)];   [UTest(1)*ones(1,3), UTest(1:end-3)];   [UTest(1)*ones(1,4), UTest(1:end-4)];
    [UTest(1)*ones(1,5), UTest(1:end-5)];   [UTest(1)*ones(1,6), UTest(1:end-6)];   [UTest(1)*ones(1,7), UTest(1:end-7)];   [UTest(1)*ones(1,8), UTest(1:end-8)];
    [UTest(1)*ones(1,9), UTest(1:end-9)];   [UTest(1)*ones(1,10), UTest(1:end-10)]; [UTest(1)*ones(1,11), UTest(1:end-11)]; [UTest(1)*ones(1,12), UTest(1:end-12)];
    [zeros(1,1), iMeasTest(1:end-1)];   [zeros(1,2), iMeasTest(1:end-2)];   [zeros(1,3), iMeasTest(1:end-3)];   [zeros(1,4), iMeasTest(1:end-4)];
    [zeros(1,5), iMeasTest(1:end-5)];   [zeros(1,6), iMeasTest(1:end-6)];   [zeros(1,7), iMeasTest(1:end-7)];   [zeros(1,8), iMeasTest(1:end-8)];
    [zeros(1,9), iMeasTest(1:end-9)];   [zeros(1,10), iMeasTest(1:end-10)]; [zeros(1,11), iMeasTest(1:end-11)]; [zeros(1,12), iMeasTest(1:end-12)];
    [zeros(1,1), omegaMeasTest(1:end-1)];   [zeros(1,2), omegaMeasTest(1:end-2)];   [zeros(1,3), omegaMeasTest(1:end-3)];   [zeros(1,4), omegaMeasTest(1:end-4)];
    [zeros(1,5), omegaMeasTest(1:end-5)];   [zeros(1,6), omegaMeasTest(1:end-6)];   [zeros(1,7), omegaMeasTest(1:end-7)];   [zeros(1,8), omegaMeasTest(1:end-8)];
    [zeros(1,9), omegaMeasTest(1:end-9)];   [zeros(1,10), omegaMeasTest(1:end-10)]; [zeros(1,11), omegaMeasTest(1:end-11)]; [zeros(1,12), omegaMeasTest(1:end-12)]
];
xInputTest = dlarray(xInputTest ./ xScale, "CB");

% 1. Nyers egyenlet (b_lin-nel)
dOmegaMeasTest = (omegaMeasTest - [0, omegaMeasTest(1:end-1)]) / dt;
loadEqTest = (Kt * iMeasTest - b_lin * omegaMeasTest - J * dOmegaMeasTest)';

% 2. IIR szűrt egyenlet (b_lin-nel)
iSmoothTest = zeros(size(iMeasTest));
omegaSmoothTest = zeros(size(omegaMeasTest));
iSmoothTest(1) = iMeasTest(1);
omegaSmoothTest(1) = omegaMeasTest(1);
for k = 2:length(tTest)
    iSmoothTest(k) = alpha * iSmoothTest(k-1) + (1 - alpha) * iMeasTest(k);
    omegaSmoothTest(k) = alpha * omegaSmoothTest(k-1) + (1 - alpha) * omegaMeasTest(k);
end
dOmegaSmoothTest = (omegaSmoothTest - [0, omegaSmoothTest(1:end-1)]) / dt;
loadEqFiltTest = (Kt * iSmoothTest - b_lin * omegaSmoothTest - J * dOmegaSmoothTest)';

% 3. Sima NN és 4. PINN
yNNTest = extractdata(predict(netNN, xInputTest))';
loadNNTest = yNNTest(:, 3);

yPINNTest = extractdata(predict(netPINN, xInputTest))';
loadPINNTest = yPINNTest(:, 3);


%% Kiértékelés
stepMask = abs(tTest - 1.5) <= 0.10 | abs(tTest - 4.5) <= 0.10 | abs(tTest - 8.0) <= 0.10;
plateauMask = ~stepMask;
calcRMSE = @(est, ref) sqrt(mean((est - ref).^2));

methods = {
    '1. Nyers egyenlet (b_lin)',          loadEqTest;
    '2. Szűrt egyenlet (IIR, b_lin)',     loadEqFiltTest;
    '3. Sima NN (fizika nélkül, b_lin)',  loadNNTest;
    '4. PINN (tanult súrlódással)',       loadPINNTest
};

fprintf('\n--- TESZT EREDMÉNYEK (nemlineáris súrlódású motor) ---\n');
fprintf('%-36s | %-12s | %-12s | %-12s\n', 'Módszer', 'Teljes [Nm]', 'Plató [Nm]', 'Lépcső [Nm]');
fprintf('---------------------------------------------------------------------------------\n');
for m = 1:size(methods, 1)
    est = methods{m, 2};
    fprintf('%-36s | %12.6f | %12.6f | %12.6f\n', ...
        methods{m, 1}, calcRMSE(est, loadTest), calcRMSE(est(plateauMask), loadTest(plateauMask)), calcRMSE(est(stepMask), loadTest(stepMask)));
end


%% Ábrák
figure;

subplot(3,1,1)
plot(tTest, loadEqTest, 'g-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.1)
title('1. Nyers egyenlet (b\_lin) vs. PINN')
ylabel('Terhelés [Nm]')
ylim([-0.1, 0.25])
legend('Egyenlet (zajos)', 'ODE45', 'PINN')
grid on

subplot(3,1,2)
plot(tTest, loadEqFiltTest, 'm-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.2)
title('2. IIR szűrt egyenlet (b\_lin) vs. PINN')
ylabel('Terhelés [Nm]')
ylim([-0.1, 0.25])
legend('Szűrt egyenlet (IIR)', 'ODE45', 'PINN')
grid on

subplot(3,1,3)
plot(tTest, loadNNTest, 'c-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.2)
title('3. Sima NN (fizika nélkül) vs. PINN')
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
ylim([-0.1, 0.25])
legend('Sima NN', 'ODE45', 'PINN')
grid on


% Súrlódási karakterisztika ábra
omegaGrid = linspace(0, max(omegaMeas), 200);
fricTrueGrid = friction(omegaGrid);
fricLinGrid = b_lin * omegaGrid;
fricPINNGrid = extractdata(predict(netFric, dlarray(omegaGrid / max(abs(omegaMeas)), "CB")));

figure;
plot(omegaGrid, fricTrueGrid, 'b-', omegaGrid, fricLinGrid, 'm--', omegaGrid, fricPINNGrid, 'r--', 'LineWidth', 1.5)
xlabel('Szögsebesség [rad/s]')
ylabel('Súrlódási nyomaték [Nm]')
title('Súrlódási karakterisztika azonosítása')
legend('Valódi súrlódás', 'Lineáris közelítés (b\_lin)', 'PINN tanult súrlódás', 'Location', 'northwest')
grid on

disp("Lefutott minden :)");


function [loss, gradients] = modelLoss_DataOnlyNN(net, xInput, yDataNN, yScaleNN)
    x = forward(net, xInput);
    loss = mean(((x - yDataNN) ./ yScaleNN).^2, "all");
    [gradients] = dlgradient(loss, net.Learnables);
end

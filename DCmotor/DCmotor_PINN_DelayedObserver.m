clear;
clc;
clf;
close all;

rng(42);

odeRef = load("DCmotor_ODE45_reference_DelayedObserver.mat");
dt = odeRef.t(2) - odeRef.t(1);

noiseLevel = 0.0;
iMeas = odeRef.y(:, 1)' + noiseLevel * randn(size(odeRef.y(:, 1)'));
omegaMeas = odeRef.y(:, 2)' + noiseLevel * randn(size(odeRef.y(:, 2)'));
U = odeRef.U';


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

% Neural Network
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
net = dlnetwork(layers);

% lambda values
lambdaPhysics = 5;
lambdaData = 20;

% Adam optimizer parameters
numAdamIterations = 20000;
learningRate = 1e-3;
averageGrad = [];
averageSqGrad = [];
lossHistoryAdam = zeros(numAdamIterations, 1);


% Training
trainingTimer = tic;

for iter = 1:numAdamIterations
    if iter <= 10000
        learningRate = 1e-3;
    elseif iter <= 15000
        learningRate = 3e-4;
    else
        learningRate = 1e-4;
    end

    [loss, gradients, physicsLoss, dataLoss] = dlfeval(...
        @DCmotor_modelLoss_DelayedObserver, net, xInput, yData, dt,...
        odeRef.R, odeRef.L, odeRef.J, odeRef.b,...
        odeRef.Kt, odeRef.Ke, uData,...
        lambdaPhysics, lambdaData);
    
    [net, averageGrad, averageSqGrad] = adamupdate(net, gradients, averageGrad, averageSqGrad, iter, learningRate);
    lossHistoryAdam(iter) = extractdata(loss);

    if mod(iter, 500) == 0 || iter == 1
        disp("Iteration: " + iter + ...
            ", Total Loss: " + extractdata(loss) + ...
            ", Physics Loss: " + extractdata(physicsLoss) + ...
            ", Data Loss: " + extractdata(dataLoss));
    end
end


trainingTimeSeconds = toc(trainingTimer);
fprintf("Training time: %.2f seconds\n", trainingTimeSeconds);

figure

semilogy(1:length(lossHistoryAdam), lossHistoryAdam, "LineWidth",2)
hold on


yPINN = extractdata(predict(net, xInput))';


dOmegaMeas = (omegaMeas - [0, omegaMeas(1:end-1)]) / dt;
loadEq = (odeRef.Kt * iMeas - odeRef.b * omegaMeas - odeRef.J * dOmegaMeas)';

rmse = sqrt(mean((yPINN(:, 1:2) - odeRef.y(:, 1:2)).^2, 1));
rmseLoadTorq = sqrt(mean((yPINN(:, 3) - odeRef.load_torque).^2, 1));
rmseLoadEq = sqrt(mean((loadEq - odeRef.load_torque).^2, 1));

fprintf('RMSE áram:                %.6g A\n', rmse(1));
fprintf('RMSE szögsebesség:        %.6g rad/s\n', rmse(2));
fprintf('RMSE terhelés (PINN):     %.6g Nm\n', rmseLoadTorq);
fprintf('RMSE terhelés (Egyenlet): %.6g Nm\n', rmseLoadEq);

figure;

subplot(3,1,1)
plot(odeRef.t, iMeas, 'g.', odeRef.t, odeRef.y(:,1), 'b-', odeRef.t, yPINN(:,1), 'r--')
ylabel('Áram [A]')
legend('Mérés (zajos)', 'ODE45', 'PINN')
grid on

subplot(3,1,2)
plot(odeRef.t, omegaMeas, 'g.', odeRef.t, odeRef.y(:,2), 'b-', odeRef.t, yPINN(:,2), 'r--')
ylabel('Szögsebesség [rad/s]')
legend('Mérés (zajos)', 'ODE45', 'PINN')
grid on

subplot(3,1,3)
plot(odeRef.t, loadEq, 'g-', odeRef.t, odeRef.load_torque, 'b-', odeRef.t, yPINN(:,3), 'r--', 'LineWidth', 1.2)
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
legend('Egyenlet (zajos)', 'ODE45', 'PINN')
grid on


%% Tesztelés nem látott feszültség- és terhelésprofilon
U_test = @(t) 5 * (t < 3.0) + 10 * (t >= 3.0 & t < 7.0) + 7 * (t >= 7.0);
load_torque_test = @(t) 0 * (t < 1.5) + 0.05 * (t >= 1.5 & t < 4.5) + 0.12 * (t >= 4.5 & t < 8.0) + 0 * (t >= 8.0);

eqTest = @(t, y) [(U_test(t) - odeRef.R*y(1) - odeRef.Ke*y(2))/odeRef.L;
                  (odeRef.Kt*y(1) - odeRef.b*y(2) - load_torque_test(t))/odeRef.J;
                  y(2)];

tTestGrid = (0:dt:10)';
[tTest, yTest] = ode45(eqTest, tTestGrid, [0; 0; 0]);
UTest = U_test(tTest)';
loadTest = load_torque_test(tTest);

noiseLevelTest = 0.01;

iMeasTest = yTest(:, 1)' + noiseLevelTest * randn(size(yTest(:, 1)'));
omegaMeasTest = yTest(:, 2)' + noiseLevelTest * randn(size(yTest(:, 2)'));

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

yPINNTest = extractdata(predict(net, xInputTest))';

dOmegaMeasTest = (omegaMeasTest - [0, omegaMeasTest(1:end-1)]) / dt;
loadEqTest = (odeRef.Kt * iMeasTest - odeRef.b * omegaMeasTest - odeRef.J * dOmegaMeasTest)';

rmseTest = sqrt(mean((yPINNTest(:, 1:2) - yTest(:, 1:2)).^2, 1));
rmseLoadTorqTest = sqrt(mean((yPINNTest(:, 3) - loadTest).^2, 1));
rmseLoadEqTest = sqrt(mean((loadEqTest - loadTest).^2, 1));

fprintf('\n--- TESZT (nem látott terhelésprofil | train noise = %.4f, test noise = %.4f) ---\n', noiseLevel, noiseLevelTest);
fprintf('RMSE áram (Teszt):                %.6g A\n', rmseTest(1));
fprintf('RMSE szögsebesség (Teszt):        %.6g rad/s\n', rmseTest(2));
fprintf('RMSE terhelés (PINN - Teszt):     %.6g Nm\n', rmseLoadTorqTest);
fprintf('RMSE terhelés (Egyenlet - Teszt): %.6g Nm\n', rmseLoadEqTest);

figure;

subplot(3,1,1)
plot(tTest, iMeasTest, 'g.', tTest, yTest(:,1), 'b-', tTest, yPINNTest(:,1), 'r--')
title('Tesztelés nem látott terhelésprofilon')
ylabel('Áram [A]')
legend('Mérés (zajos)', 'ODE45', 'PINN')
grid on

subplot(3,1,2)
plot(tTest, omegaMeasTest, 'g.', tTest, yTest(:,2), 'b-', tTest, yPINNTest(:,2), 'r--')
ylabel('Szögsebesség [rad/s]')
legend('Mérés (zajos)', 'ODE45', 'PINN')
grid on

subplot(3,1,3)
plot(tTest, loadEqTest, 'g-', tTest, loadTest, 'b-', tTest, yPINNTest(:,3), 'r--', 'LineWidth', 1.2)
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
legend('Egyenlet (zajos)', 'ODE45', 'PINN')
grid on

disp("Lefutott minden :)");

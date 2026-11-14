clear;
clc;
clf;
close all;

R = 2.0; % armature resistance [ohms]
L = 0.5; % armature inductance [H]
J = 0.02; % rotor inertia [kg*m^2]
b = 0.2; % viscous friction coefficient [Nm*s]
Kt = 0.1; % motor torque constant [Nm/A]
Ke = 0.1; % back EMF constant [Vs/rad]

y0 = [0; 0; 0]; % initial state: [current; angular velocity; angular position]
t = linspace(0, 10, 1000); 

% Változó feszültség (több felfutó és lefutó lépcsővel: 4 V - 12 V) és eltolt idejű terhelés (0 - 0.2 Nm)
U = @(t) 6 * (t < 2.0) + 12 * (t >= 2.0 & t < 4.0) + 8 * (t >= 4.0 & t < 6.0) + 4 * (t >= 6.0 & t < 8.0) + 11 * (t >= 8.0 & t < 9.0) + 6 * (t >= 9.0);
load_torque = @(t) 0 * (t < 1.0) + 0.1 * (t >= 1.0 & t < 3.0) + 0.2 * (t >= 3.0 & t < 5.0) + 0.05 * (t >= 5.0 & t < 7.0) + 0.15 * (t >= 7.0 & t < 8.5) + 0 * (t >= 8.5);

% State equations
eq = @(t, y) [(U(t) - R*y(1) - Ke*y(2))/L;
              (Kt*y(1) - b*y(2) - load_torque(t))/J;
              y(2)];

[t, y] = ode45(eq, t, y0);

U = U(t);
load_torque = load_torque(t);

save('DCmotor_ODE45_reference_DelayedObserver.mat', 't', 'y', 'R', 'L', 'J', 'b', 'Kt', 'Ke', 'U', 'load_torque');


figure;

subplot(4,1,1)
plot(t, y(:,1))
ylabel('Áram [A]')
grid on

subplot(4,1,2)
plot(t, y(:,2))
ylabel('Szögsebesség [rad/s]')
grid on

subplot(4,1,3)
plot(t, U, 'LineWidth', 1.5)
ylabel('Feszültség [V]')
grid on

subplot(4,1,4)
plot(t, load_torque, 'LineWidth', 1.5)
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
grid on

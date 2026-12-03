# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Features  
- `pyadm1.settings`: settings that may be changed through an API, as Pydantic models with versions (author, reason, rollback), JSON merge patch changes and guard limits; `PlantSettings` with `read_settings(plant)` / `apply_settings(plant, settings)` for ADM1 parameter overrides, digester temperature and feed, ODE solver options, CHP ratings and substrate prices. The framework (`SettingsModel`, `SettingsService`, stores, `Guards`, `SettingsBound`, `parameter_model`) is shared by the calibration, estimation and control packages  
- `ADM1.get_effective_parameters()` returns the parameter values the ODE uses, `ADMParams.calibration_parameter_names()` the names a calibration may set  
- `Digester.solver_options` (method, rtol, atol, max_step_fraction) replaces the `ADM1_SOLVE_*` environment variables per digester and is kept in the plant JSON  

### Documentation  
- User guide page "Settings through an API" and API reference page, in German and English  

## [0.1.0] - 2026-02-18

### Documentation  
- Initial bilingual documentation setup with MkDocs  
- Google-style docstrings implementation  
- CI/CD for automated deployment  

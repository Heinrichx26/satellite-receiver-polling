from tmc_verify import contact_checks, forecast_checks, policy_checks, test_checks


def main():
    if not __debug__:
        raise RuntimeError('Run the checks with Python assertions enabled.')
    sample, policy = policy_checks()
    weather = contact_checks(sample)
    tests = test_checks(sample)
    forecasts = forecast_checks(sample, verify_sources=False)
    print(f"{policy['windows']} windows; {policy['feasible_cases']} feasible window-duration cases")
    print(f"Five seconds: {policy['eligible_at_5s']} windows; {policy['single']} single-batch requests, "
          f"{policy['adaptive']} adaptive requests; {policy['snapshot_seconds']} s of guaranteed gain")
    print(f"Savings: one plan {policy['saving']:.1%}; two plans {policy['two_plan_saving']:.1%}; "
          f"any plan at most {policy['all_plan_saving_upper_bound']:.1%}")
    print(f"Verified {weather['switches']} switches, {len(tests)} baseline totals, "
          f"and {forecasts['evaluations']} forecast evaluations.")


if __name__ == '__main__':
    main()

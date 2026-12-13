// Generated from product/validation/extension/results.json by views.py.
export default {
  "title": "What happens to unused sensor credits at trial boundaries?",
  "answer": "On 9,829 windows at 1,957 calls, margin routing reached 53.04% with group rollover and 53.10% with fractional credit. Only rollover recognized any standing windows (1 of 2,367).",
  "metric": "Average participant accuracy across all windows (%)",
  "unit": "%",
  "digits": 3,
  "method": "Replay all 624 residual windows alongside the original 9,205. At each trial end, expire the unfinished group, carry it into the next trial, or keep fractional credit and spend each earned call within the current trial. Both rules were trained on UCI participants.",
  "boundary": "Window order is observed within each trial. Numeric trial order between sessions is a replay assumption. Calls use buffered signals and do not measure energy savings.",
  "source": "MotionSense · sensor transfer from UCI HAR",
  "sourceUrl": "https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4",
  "key": "wear",
  "tag": "624 final windows",
  "teaser": "Carrying unused sensor calls forward caught just one of 2,367 standing windows.",
  "action": "Check trial ends",
  "filter": "Measure",
  "code": "https://github.com/limingrui679-design/wearable-activity-triage/tree/main/product/validation/extension",
  "views": [
    {
      "name": "All windows",
      "note": "An expired block uses fewer calls. Compare rollover to proportional credit for an equal total of 1,957. Accuracy is averaged by person.",
      "rows": [
        [
          "Margin · Expire",
          53.052116,
          "1,841 calls · 0 on tails · standing 0/2,367"
        ],
        [
          "Margin · Roll over",
          53.036966,
          "1,957 calls · 116 on tails · standing 1/2,367"
        ],
        [
          "Margin · Proportional",
          53.103507,
          "1,957 calls · 116 on tails · standing 0/2,367"
        ],
        [
          "Learned · Expire",
          52.940125,
          "1,841 calls · 0 on tails · standing 0/2,367"
        ],
        [
          "Learned · Roll over",
          53.010212,
          "1,957 calls · 123 on tails · standing 1/2,367"
        ],
        [
          "Learned · Proportional",
          52.980945,
          "1,957 calls · 116 on tails · standing 0/2,367"
        ]
      ],
      "metric": "Average participant accuracy across all windows (%)",
      "unit": "%",
      "digits": 3
    },
    {
      "name": "Extra readings",
      "note": "Only incomplete groups are counted here. Extra readings can correct errors or overturn correct predictions.",
      "rows": [
        [
          "Margin · Expire",
          0,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Margin · Roll over",
          116,
          "7 tail corrections and 4 reversals"
        ],
        [
          "Margin · Proportional",
          116,
          "6 tail corrections and 1 reversals"
        ],
        [
          "Learned · Expire",
          0,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Learned · Roll over",
          123,
          "7 tail corrections and 3 reversals"
        ],
        [
          "Learned · Proportional",
          116,
          "4 tail corrections and 0 reversals"
        ]
      ],
      "metric": "Calls on residual windows",
      "unit": "",
      "digits": 0
    },
    {
      "name": "Residual accuracy",
      "note": "Select a baseline to see how much the last few windows changed.",
      "rows": [
        [
          "Margin · Expire",
          253,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Margin · Roll over",
          256,
          "7 tail corrections and 4 reversals"
        ],
        [
          "Margin · Proportional",
          258,
          "6 tail corrections and 1 reversals"
        ],
        [
          "Learned · Expire",
          253,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Learned · Roll over",
          257,
          "7 tail corrections and 3 reversals"
        ],
        [
          "Learned · Proportional",
          257,
          "4 tail corrections and 0 reversals"
        ]
      ],
      "metric": "Correct predictions on 624 residual windows",
      "unit": "",
      "digits": 0
    },
    {
      "name": "Standing",
      "note": "Only rollover detected a standing window, once with each trigger. A small average change can conceal failure on an entire class.",
      "rows": [
        [
          "Margin · Expire",
          0,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Margin · Roll over",
          1,
          "7 tail corrections and 4 reversals"
        ],
        [
          "Margin · Proportional",
          0,
          "6 tail corrections and 1 reversals"
        ],
        [
          "Learned · Expire",
          0,
          "0 tail corrections and 0 reversals"
        ],
        [
          "Learned · Roll over",
          1,
          "7 tail corrections and 3 reversals"
        ],
        [
          "Learned · Proportional",
          0,
          "4 tail corrections and 0 reversals"
        ]
      ],
      "metric": "Standing windows recognized out of 2,367",
      "unit": "",
      "digits": 0
    },
    {
      "name": "Source order",
      "note": "Window order within trials is fixed. Only the sequence of trials changes. The size and direction of the difference depend on this assumption.",
      "rows": [
        [
          "Margin · Expire",
          53.052116,
          "0 extra calls at trial ends"
        ],
        [
          "Margin · Roll over",
          53.058783,
          "115 extra calls at trial ends"
        ],
        [
          "Margin · Proportional",
          53.125434,
          "116 extra calls at trial ends"
        ],
        [
          "Learned · Expire",
          52.940125,
          "0 extra calls at trial ends"
        ],
        [
          "Learned · Roll over",
          53.016373,
          "113 extra calls at trial ends"
        ],
        [
          "Learned · Proportional",
          53.012338,
          "116 extra calls at trial ends"
        ]
      ],
      "metric": "Average participant accuracy across all windows (%)",
      "unit": "%",
      "digits": 3
    },
    {
      "name": "Reverse order",
      "note": "Window order within trials is fixed. Only the sequence of trials changes. The size and direction of the difference depend on this assumption.",
      "rows": [
        [
          "Margin · Expire",
          53.052116,
          "0 extra calls at trial ends"
        ],
        [
          "Margin · Roll over",
          53.106417,
          "113 extra calls at trial ends"
        ],
        [
          "Margin · Proportional",
          53.092802,
          "116 extra calls at trial ends"
        ],
        [
          "Learned · Expire",
          52.940125,
          "0 extra calls at trial ends"
        ],
        [
          "Learned · Roll over",
          53.116847,
          "111 extra calls at trial ends"
        ],
        [
          "Learned · Proportional",
          52.991109,
          "116 extra calls at trial ends"
        ]
      ],
      "metric": "Average participant accuracy across all windows (%)",
      "unit": "%",
      "digits": 3
    }
  ]
};

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      // Ported screens were sized for the sibling project's denser dark
      // theme; bumped a step up across the board rather than overriding
      // every individual className.
      fontSize: {
        xs:   ['13px', { lineHeight: '1.4' }],
        sm:   ['15px', { lineHeight: '1.5' }],
        base: ['17px', { lineHeight: '1.6' }],
        lg:   ['19px', { lineHeight: '1.5' }],
        xl:   ['22px', { lineHeight: '1.4' }],
        '2xl':['26px', { lineHeight: '1.3' }],
      },
      boxShadow: {
        'popover': '0 12px 32px -8px rgba(0,0,0,0.18), 0 0 0 1px rgba(0,0,0,0.04)',
      },
    },
  },
  plugins: [],
}

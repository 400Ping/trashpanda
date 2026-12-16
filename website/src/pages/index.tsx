import React from 'react';
import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import {useBrand} from '../brand';
import styles from './index.module.css';

const stages = [
  {
    title: 'Prepare',
    text: 'Tokenize local documents, pack sequences and record which sources contributed to each split.',
    to: '/docs/implementation/data',
  },
  {
    title: 'Train',
    text: 'Choose a model and recipe, initialize the weights from scratch and run the first updates.',
    to: '/docs/models',
  },
  {
    title: 'Resume',
    text: 'Restart from a checkpoint and continue with the same data, model and training settings.',
    to: '/docs/implementation/training',
  },
  {
    title: 'Evaluate',
    text: 'Measure loss on the validation split and sample a continuation from a fixed prompt.',
    to: '/docs/getting-started#evaluate-sample-and-export',
  },
  {
    title: 'Export',
    text: 'Package the model and tokenizer together, then reload them offline to check the export.',
    to: '/docs/implementation/export',
  },
  {
    title: 'Verify',
    text: 'Check file hashes and follow the links between provenance records without loading the model.',
    to: '/docs/implementation/provenance',
  },
];

export default function Home() {
  const brand = useBrand();
  return (
    <Layout
      title="Language model experiments"
      description="Train a small language model from scratch, resume a checkpoint and verify the exported files offline.">
      <main className={styles.page}>
        <header className={styles.hero}>
          <div>
            <p className={styles.label}>Experimental training toolkit</p>
            <h1>{brand.name}</h1>
            <p className={styles.intro}>
              Train a language model from scratch. Trace the exported weights back to the checkpoints, data and settings behind the run.
            </p>
            <div className={styles.actions}>
              <Link className="button button--primary button--lg" to="/docs/getting-started">
                CPU quickstart <span aria-hidden="true">→</span>
              </Link>
              <Link to="/docs/">Browse documentation</Link>
            </div>
          </div>
          <img className={styles.art} src={brand.hero} alt="" />
        </header>
        <section className={styles.workflow} aria-labelledby="workflow">
          <p className={styles.label}>The workflow</p>
          <div className={styles.heading}>
            <h2 id="workflow">From source to export</h2>
            <p>The CPU quickstart uses a generated 32-token vocabulary and six training updates. Once installed, it runs offline.</p>
          </div>
          <ol className={styles.stages}>
            {stages.map(({title, text, to}, index) => (
              <li key={title}>
                <h3>
                  <span className={styles.number} aria-hidden="true">0{index + 1}</span>
                  <Link to={to}>{title} <span aria-hidden="true">→</span></Link>
                </h3>
                <p>{text}</p>
              </li>
            ))}
          </ol>
        </section>
        <section className={styles.scope} aria-labelledby="scope">
          <div>
            <p className={styles.label}>Experimental scope</p>
            <h2 id="scope">What the checks tell you</h2>
          </div>
          <div>
            <p>
              The tiny run tests whether the training steps work together. It doesn’t measure model quality or demonstrate recovery after machine loss. The <Link to="/docs/models">supported models</Link> are training recipes, not pretrained weights.
            </p>
            <p>
              An unsigned export can pass <Link to="/docs/implementation/provenance">integrity checks</Link> without proving who made it. You still need to decide which sources to trust and whether you have permission to use the data.
            </p>
            <div className={styles.actions}>
              <Link to="/docs/testing">Testing and CI <span aria-hidden="true">→</span></Link>
              <Link to="/docs/roadmap/">Software roadmap <span aria-hidden="true">→</span></Link>
            </div>
          </div>
        </section>
      </main>
    </Layout>
  );
}
